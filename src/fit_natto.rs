use anyhow::{bail, Context, Result};
use clap::Args;
use fqtl_rs::io::genotype::{GenomicRegion, GenotypeMatrix, GenotypeReader};
use fqtl_rs::io::parquet::{write_table, Column};
use fqtl_rs::io::plink::BedReader;
use fqtl_rs::io::results::{write_parameters, write_variant_results, VariantRow};
use fqtl_rs::io::text::{mkdir_parent, read_lines_of_words};
use fqtl_rs::natto::rounds::NUM_CUTS;
use fqtl_rs::natto::{self, compute_genotype_pcs, NattoParams, NattoResult};
use log::{info, warn};
use nalgebra::DMatrix;
use rust_htslib::tpool::ThreadPool;
use rustc_hash::FxHashMap as HashMap;

#[derive(Args, Debug, Clone)]
pub struct NattoArgs {
    #[arg(long, help = "PLINK BED file prefix (without .bed/.bim/.fam)")]
    pub bed_prefix: Box<str>,

    #[arg(long, help = "Phenotype table: header, first column = individual id")]
    pub pheno: Box<str>,

    #[arg(long, help = "Phenotype column name (default: the first data column)")]
    pub pheno_col: Option<Box<str>>,

    #[arg(
        long,
        help = "Confounder table: header, first column = individual id (omit = empty W)"
    )]
    pub covar: Option<Box<str>>,

    #[arg(
        long,
        help = "Genome-wide PLINK prefix for ancestry PCs, appended to W (variants also in the tested set are dropped)"
    )]
    pub pc_bed: Option<Box<str>>,

    #[arg(long, default_value = "5", help = "Number of PCs from --pc-bed")]
    pub num_pcs: usize,

    #[arg(long, help = "Chromosome to analyze")]
    pub chromosome: Option<Box<str>>,

    #[arg(long, help = "Left genomic position bound (bp)")]
    pub left_bound: Option<u64>,

    #[arg(long, help = "Right genomic position bound (bp)")]
    pub right_bound: Option<u64>,

    #[arg(
        short = 'L',
        long,
        default_value = "5",
        help = "Maximum number of selections"
    )]
    pub max_effects: usize,

    #[arg(long, default_value = "5", help = "Cross-fitting folds")]
    pub num_folds: usize,

    #[arg(long, default_value = "0.95", help = "Credible-set coverage")]
    pub coverage: f64,

    #[arg(
        long,
        default_value = "0.01",
        help = "Clip propensities to [clip, 1-clip]"
    )]
    pub clip: f64,

    #[arg(
        long,
        help = "Stopping cutoff on |z| (default: Bonferroni, qnorm(1 - 0.05/(2p)))"
    )]
    pub cutoff: Option<f64>,

    #[arg(
        long,
        default_value = "0.2",
        help = "ABF prior sd of an effect, as a fraction of sd(y)"
    )]
    pub prior_sd_ratio: f64,

    #[arg(
        long,
        default_value = "10",
        help = "Drop a cut if an arm has fewer samples in a training fold"
    )]
    pub min_arm: usize,

    #[arg(
        long,
        default_value = "8",
        help = "Max factor levels of each eta (else quantile bins)"
    )]
    pub max_eta_levels: usize,

    #[arg(long, default_value = "42", help = "Random seed (fold assignment)")]
    pub seed: u64,

    #[arg(
        long,
        default_value = "0",
        help = "Backfitting sweeps after the forward rounds (0 = off); stops early when credible sets settle"
    )]
    pub backfit_sweeps: usize,

    #[arg(short, long, help = "Output prefix")]
    pub output: Box<str>,
}

/// A numeric table keyed by its first column (individual id).
struct IdTable {
    /// Data column names (the id column excluded).
    names: Vec<Box<str>>,
    rows: HashMap<Box<str>, Vec<f64>>,
}

/// Read a table with a header whose first column is the individual id.
fn read_id_table(path: &str) -> Result<IdTable> {
    let tab = read_lines_of_words(path, 0)?;
    let names: Vec<Box<str>> = tab.header.iter().skip(1).cloned().collect();
    let mut rows = HashMap::default();
    let mut bad = 0usize;
    for line in tab.lines {
        if line.is_empty() {
            continue;
        }
        let vals = line[1..]
            .iter()
            .map(|v| {
                v.parse::<f64>().unwrap_or_else(|_| {
                    bad += 1;
                    f64::NAN
                })
            })
            .collect();
        if rows.insert(line[0].clone(), vals).is_some() {
            bail!("duplicate id '{}' in {}", line[0], path);
        }
    }
    if bad > 0 {
        warn!("{path}: {bad} non-numeric cells read as missing; their rows are dropped");
    }
    Ok(IdTable { names, rows })
}

pub fn fit_natto(args: &NattoArgs) -> Result<()> {
    mkdir_parent(&args.output)?;

    // ── data ────────────────────────────────────────────────────────────
    let region = GenomicRegion::new(args.chromosome.clone(), args.left_bound, args.right_bound);
    let geno = BedReader::new(&args.bed_prefix)?.read(None, Some(region))?;

    let pheno = read_id_table(&args.pheno)?;
    let pcol = match &args.pheno_col {
        Some(c) => pheno
            .names
            .iter()
            .position(|n| n == c)
            .with_context(|| format!("no column '{c}' in {}", args.pheno))?,
        None => 0,
    };
    let covar = args.covar.as_deref().map(read_id_table).transpose()?;

    let keep: Vec<usize> = (0..geno.num_individuals())
        .filter(|&i| {
            let id = &geno.individual_ids[i];
            let y_ok = pheno
                .rows
                .get(id)
                .and_then(|r| r.get(pcol))
                .is_some_and(|v| v.is_finite());
            let w_ok = covar.as_ref().is_none_or(|t| {
                t.rows
                    .get(id)
                    .is_some_and(|r| r.len() == t.names.len() && r.iter().all(|v| v.is_finite()))
            });
            y_ok && w_ok
        })
        .collect();
    let n = keep.len();
    let p = geno.num_snps();
    info!(
        "natto: {} of {} individuals, {} variants",
        n,
        geno.num_individuals(),
        p
    );

    let y: Vec<f64> = keep
        .iter()
        .map(|&i| pheno.rows[&geno.individual_ids[i]][pcol])
        .collect();
    let w = match &covar {
        Some(t) => DMatrix::from_fn(n, t.names.len(), |r, c| {
            t.rows[&geno.individual_ids[keep[r]]][c]
        }),
        None => DMatrix::zeros(n, 0),
    };
    let w = match &args.pc_bed {
        Some(prefix) => {
            let pcs = ancestry_pcs(prefix, &geno, &keep, args.num_pcs)?;
            let mut wp = DMatrix::zeros(n, w.ncols() + pcs.ncols());
            wp.columns_mut(0, w.ncols()).copy_from(&w);
            wp.columns_mut(w.ncols(), pcs.ncols()).copy_from(&pcs);
            wp
        }
        None => w,
    };
    let g = dosage_matrix(&geno, &keep);

    // ── fit ─────────────────────────────────────────────────────────────
    let params = NattoParams {
        max_effects: args.max_effects,
        num_folds: args.num_folds,
        coverage: args.coverage,
        clip: args.clip,
        cutoff: args.cutoff,
        prior_sd_ratio: args.prior_sd_ratio,
        min_arm: args.min_arm,
        max_eta_levels: args.max_eta_levels,
        seed: args.seed,
        backfit_sweeps: args.backfit_sweeps,
        ..NattoParams::default()
    };
    let res = natto::fit_natto(&y, &g, &w, &params)?;

    // ── output ──────────────────────────────────────────────────────────
    let out = &args.output;
    let tpool = ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    let last = res.last();
    let rows: Vec<VariantRow> = (0..p)
        .map(|j| VariantRow {
            snp_idx: j,
            labels: vec![],
            pip: res.pip[j] as f32,
            effect_mean: last.theta[j] as f32,
            effect_std: last.se[j] as f32,
            z_marginal: res.first().z[j] as f32,
        })
        .collect();
    write_variant_results(&format!("{out}.variants.bed.gz"), &[], &rows, &geno, &tpool)?;
    write_history(&format!("{out}.history.parquet"), &res, &geno)?;

    let cs: Vec<Vec<&str>> = res
        .credible_sets
        .iter()
        .map(|s| s.iter().map(|&j| geno.snp_ids[j].as_ref()).collect())
        .collect();
    write_parameters(
        &format!("{out}.params.json"),
        &serde_json::json!({
            "method": "natto",
            "num_individuals": n,
            "num_variants": p,
            "covariates": w.ncols(),
            "rounds_run": res.history.len(),
            "cutoff": res.cutoff,
            "backfit_sweeps_run": res.backfit_sweeps_run,
            "credible_sets": cs,
            "args": format!("{args:?}"),
        }),
    )?;
    info!(
        "natto: {} rounds, credible sets {:?}",
        res.history.len(),
        cs
    );
    Ok(())
}

/// Top `k` PCs of the genome-wide genotypes at `prefix`, for the kept
/// individuals in order. Variants that are also being fine-mapped are dropped,
/// since a PC built from them would reveal each one's own genotype.
fn ancestry_pcs(
    prefix: &str,
    geno: &GenotypeMatrix,
    keep: &[usize],
    k: usize,
) -> Result<DMatrix<f64>> {
    let gw = BedReader::new(prefix)?.read(None, None)?;
    let row: HashMap<&str, usize> = gw
        .individual_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_ref(), i))
        .collect();
    let tested: rustc_hash::FxHashSet<&str> = geno.snp_ids.iter().map(|s| s.as_ref()).collect();
    let cols: Vec<usize> = (0..gw.num_snps())
        .filter(|&j| !tested.contains(gw.snp_ids[j].as_ref()))
        .collect();
    if cols.len() < gw.num_snps() {
        info!(
            "--pc-bed: dropped {} variants that are also tested",
            gw.num_snps() - cols.len()
        );
    }
    let rows = keep
        .iter()
        .map(|&i| {
            let id = &geno.individual_ids[i];
            row.get(id.as_ref())
                .copied()
                .with_context(|| format!("individual '{id}' missing from {prefix}"))
        })
        .collect::<Result<Vec<usize>>>()?;
    let g = DMatrix::from_fn(rows.len(), cols.len(), |r, c| {
        gw.genotypes[(rows[r], cols[c])] as f64
    });
    let pcs = compute_genotype_pcs(&g, k)?;
    info!("--pc-bed: {k} PCs from {} variants", cols.len());
    Ok(pcs)
}

/// Dosages of the kept individuals as 0/1/2. The reader mean-imputes missing
/// calls, leaving fractional dosages; those (and any NaN left) are rounded to
/// the nearest genotype, since the cuts need hard 0/1/2 values.
fn dosage_matrix(geno: &GenotypeMatrix, keep: &[usize]) -> DMatrix<f64> {
    let mut n_rounded = 0usize;
    let g = DMatrix::from_fn(keep.len(), geno.num_snps(), |r, j| {
        let v = geno.genotypes[(keep[r], j)] as f64;
        let h = if v.is_finite() {
            v.round().clamp(0.0, 2.0)
        } else {
            0.0
        };
        if h != v {
            n_rounded += 1;
        }
        h
    });
    if n_rounded > 0 {
        info!("rounded {n_rounded} imputed or non-integer genotype calls to 0/1/2");
    }
    g
}

/// Long table: one row per round × variant × {aggregate, cut 1, cut 2}.
fn write_history(path: &str, res: &NattoResult, geno: &GenotypeMatrix) -> Result<()> {
    let mut round = Vec::new();
    let mut variant: Vec<Box<str>> = Vec::new();
    let mut cut = Vec::new();
    let mut theta = Vec::new();
    let mut se = Vec::new();
    let mut z = Vec::new();
    let mut weight = Vec::new();
    let mut alpha = Vec::new();
    let mut selectable = Vec::new();
    for (l, st) in res.history.iter().enumerate() {
        let a = res.alpha.get(l);
        for j in 0..st.theta.len() {
            let aggregate = (0, st.theta[j], st.se[j], st.z[j], 1.0);
            let cuts = (0..NUM_CUTS).map(|c| {
                (
                    c as i32 + 1,
                    st.theta_cut[c][j],
                    st.se_cut[c][j],
                    st.z_cut[c][j],
                    st.w_cut[c][j],
                )
            });
            for (c, t, s, zz, wt) in std::iter::once(aggregate).chain(cuts) {
                round.push(l as i32 + 1);
                variant.push(geno.snp_ids[j].clone());
                cut.push(c);
                theta.push(t as f32);
                se.push(s as f32);
                z.push(zz as f32);
                weight.push(wt as f32);
                alpha.push(a.map_or(f32::NAN, |a| a[j] as f32));
                selectable.push(st.selectable[j] as i32);
            }
        }
    }
    write_table(
        path,
        &[
            ("round".into(), Column::I32(&round)),
            ("variant".into(), Column::Str(&variant)),
            ("cut".into(), Column::I32(&cut)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("w_abf".into(), Column::F32(&weight)),
            ("alpha".into(), Column::F32(&alpha)),
            ("selectable".into(), Column::I32(&selectable)),
        ],
    )?;
    info!("wrote {path}");
    Ok(())
}
