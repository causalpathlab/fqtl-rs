use anyhow::{Context, Result};
use clap::Args;
use fqtl_rs::io::genotype::{GenotypeMatrix, GenotypeReader};
use fqtl_rs::io::parquet::{write_table, Column};
use fqtl_rs::io::plink::BedReader;
use fqtl_rs::io::results::{write_parameters, write_variant_results, VariantRow};
use fqtl_rs::linalg::dmatrix::subset_columns;
use fqtl_rs::natto::rounds::{bonferroni_cutoff, NUM_CUTS};
use fqtl_rs::natto::{self, compute_genotype_pcs, NattoParams, NattoResult};
use fqtl_rs::summary_stats::pipeline::{
    filter_individuals, read_genotypes, select_ld_blocks, GenotypeInputParams,
};
use fqtl_rs::summary_stats::LdBlock;
use log::{info, warn};
use nalgebra::DMatrix;
use rust_htslib::tpool::ThreadPool;
use rustc_hash::FxHashMap as HashMap;

use super::common::{
    skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs, PhenotypeArgs, RunArgs, SeedArgs,
};

#[derive(Args, Debug, Clone)]
pub struct FitNattoArgs {
    #[command(flatten)]
    pub genotypes: GenotypeArgs,

    #[command(flatten)]
    pub phenotype: PhenotypeArgs,

    #[command(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    pub genes: GeneArgs,

    #[arg(
        long,
        help_heading = "Ancestry",
        help = "PLINK BED prefix of genome-wide variants; its top PCs join the covariates"
    )]
    pub pc_bed: Option<Box<str>>,

    #[arg(
        long,
        default_value_t = 5,
        help_heading = "Ancestry",
        help = "Number of PCs from --pc-bed"
    )]
    pub num_pcs: usize,

    #[arg(
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "NATTO",
        help = "Maximum number of selections L"
    )]
    pub num_components: usize,

    #[arg(
        long,
        default_value_t = 5,
        help_heading = "NATTO",
        help = "Cross-fitting folds"
    )]
    pub num_folds: usize,

    #[arg(
        long,
        default_value_t = 0.95,
        help_heading = "NATTO",
        help = "Credible-set coverage"
    )]
    pub coverage: f64,

    #[arg(
        long,
        default_value_t = 0.01,
        help_heading = "NATTO",
        help = "Clip propensities to [clip, 1-clip]"
    )]
    pub clip: f64,

    #[arg(
        long,
        help_heading = "NATTO",
        help = "Stopping cutoff on |z| (default: Bonferroni, qnorm(1 - 0.05/(2p)))",
        long_help = "Stopping cutoff on |z|. Default: Bonferroni, qnorm(1 - 0.05/(2p)), where p\n\
                     is the number of variants each trait is tested at: all variants, or with\n\
                     --genes the variants of the trait's block."
    )]
    pub cutoff: Option<f64>,

    #[arg(
        long,
        default_value_t = 0.2,
        help_heading = "NATTO",
        help = "ABF prior sd of an effect, as a fraction of sd(y)"
    )]
    pub prior_sd_ratio: f64,

    #[arg(
        long,
        default_value_t = 10,
        help_heading = "NATTO",
        help = "Drop a cut if an arm has fewer samples in a training fold"
    )]
    pub min_arm: usize,

    #[arg(
        long,
        default_value_t = 8,
        help_heading = "NATTO",
        help = "Max factor levels of each eta (else quantile bins)"
    )]
    pub max_eta_levels: usize,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "NATTO",
        help = "Backfitting sweeps after the forward rounds (0 = off); stops early when credible sets settle"
    )]
    pub backfit_sweeps: usize,

    #[command(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    pub run: RunArgs,
}

/// One trait's fit in one block.
struct TraitFit {
    block: usize,
    trait_idx: usize,
    res: NattoResult,
}

pub fn run(args: &FitNattoArgs) -> Result<()> {
    args.run.init()?;

    // ── data ────────────────────────────────────────────────────────────
    let mut geno = read_genotypes(&GenotypeInputParams::from(&args.genotypes))?;
    let pheno = args.phenotype.read(&geno)?;
    let total = geno.num_individuals();
    filter_individuals(&mut geno, &pheno.keep);
    let n = geno.num_individuals();
    let p = geno.num_snps();
    let names = &pheno.names;
    info!(
        "natto: {} of {} individuals, {} variants, {} traits",
        n,
        total,
        p,
        names.len()
    );

    let w = pheno.w;
    let all: Vec<usize> = (0..n).collect();
    let w = match &args.pc_bed {
        Some(prefix) => {
            let pcs = ancestry_pcs(prefix, &geno, &all, args.num_pcs)?;
            let mut wp = DMatrix::zeros(n, w.ncols() + pcs.ncols());
            wp.columns_mut(0, w.ncols()).copy_from(&w);
            wp.columns_mut(w.ncols(), pcs.ncols()).copy_from(&pcs);
            wp
        }
        None => w,
    };
    let g = dosage_matrix(&geno, &all);
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    info!("Using {} LD blocks", blocks.len());
    let assigned =
        args.genes
            .assign(&blocks, &geno, names, args.genotypes.chromosome.as_deref())?;
    let mut skipped = assigned.skipped;

    // ── fit ─────────────────────────────────────────────────────────────
    let params = NattoParams {
        num_components: args.num_components,
        num_folds: args.num_folds,
        coverage: args.coverage,
        clip: args.clip,
        // Bonferroni over every variant a trait is tested at: its own block
        // with --genes, else every block
        cutoff: args
            .cutoff
            .or_else(|| args.genes.genes.is_none().then(|| bonferroni_cutoff(p))),
        prior_sd_ratio: args.prior_sd_ratio,
        min_arm: args.min_arm,
        max_eta_levels: args.max_eta_levels,
        seed: args.rng.seed,
        backfit_sweeps: args.backfit_sweeps,
        ..NattoParams::default()
    };
    let mut fits: Vec<TraitFit> = Vec::new();
    for (b, block) in blocks.iter().enumerate() {
        let traits = &assigned.per_block[b];
        if traits.is_empty() {
            continue;
        }
        info!(
            "Block {}/{}: {} variants, {} traits",
            b + 1,
            blocks.len(),
            block.num_snps(),
            traits.len()
        );
        let g_block = g.columns(block.snp_start, block.num_snps()).into_owned();
        let y_block = subset_columns(&pheno.y, traits.iter().copied())?;
        let results = natto::fit_natto_traits(&y_block, &g_block, &w, &params)?;
        for (&t, res) in traits.iter().zip(results) {
            match res {
                Ok(res) => fits.push(TraitFit {
                    block: b,
                    trait_idx: t,
                    res,
                }),
                // reported once per trait: without --genes a trait that cannot
                // be fitted fails the same way in every block
                Err(e) if !skipped.iter().any(|(s, _)| *s == t) => {
                    warn!("trait {} in block {b}: {e}; not fitted", names[t]);
                    skipped.push((t, format!("block {b}: {e}")));
                }
                Err(_) => {}
            }
        }
    }

    // ── output ──────────────────────────────────────────────────────────
    let out = &args.run.output;
    let tpool = ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    // by position, then trait, so the file stays sorted for tabix
    let mut rows: Vec<VariantRow> = Vec::new();
    for block_fits in fits.chunk_by(|a, b| a.block == b.block) {
        let block = &blocks[block_fits[0].block];
        for j in 0..block.num_snps() {
            rows.extend(block_fits.iter().map(|f| VariantRow {
                snp_idx: block.snp_start + j,
                labels: vec![names[f.trait_idx].clone()],
                pip: f.res.pip[j] as f32,
                effect_mean: f.res.last().theta[j] as f32,
                effect_std: f.res.last().se[j] as f32,
                z_marginal: f.res.first().z_wald[j] as f32,
            }));
        }
    }
    write_variant_results(
        &format!("{out}.variants.bed.gz"),
        &["trait"],
        &rows,
        &geno,
        &tpool,
    )?;
    write_history(
        &format!("{out}.history.parquet"),
        &fits,
        &blocks,
        names,
        &geno,
    )?;

    let per_trait: Vec<serde_json::Value> = fits
        .iter()
        .map(|f| {
            let block = &blocks[f.block];
            let cs: Vec<Vec<&str>> = f
                .res
                .credible_sets
                .iter()
                .map(|s| {
                    s.iter()
                        .map(|&j| geno.snp_ids[block.snp_start + j].as_ref())
                        .collect()
                })
                .collect();
            info!(
                "natto: trait {}: credible sets {:?}",
                names[f.trait_idx], cs
            );
            serde_json::json!({
                "trait": names[f.trait_idx],
                "block": f.block,
                "num_variants": block.num_snps(),
                "rounds_run": f.res.history.len(),
                "cutoff": f.res.cutoff,
                "backfit_sweeps_run": f.res.backfit_sweeps_run,
                "credible_sets": cs,
            })
        })
        .collect();
    write_parameters(
        &format!("{out}.params.json"),
        &serde_json::json!({
            "method": "natto",
            "num_individuals": n,
            "num_variants": p,
            "covariates": w.ncols(),
            "num_blocks": blocks.len(),
            "traits": per_trait,
            "skipped_traits": skipped_json(names, &skipped),
            "args": format!("{args:?}"),
        }),
    )?;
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

/// Long table: one row per trait × round × variant × {aggregate, cut 1, cut 2}. `z` is
/// theta / se on every row (0 where the variance is degenerate). On aggregate
/// rows it is that of the ABF-weighted effect, which is anti-conservative under
/// the null (the weights favour the cut with the larger |z|): test with `z_wald`,
/// the joint Wald z of the cuts used for selection, on aggregate rows only (NaN
/// on cut rows).
fn write_history(
    path: &str,
    fits: &[TraitFit],
    blocks: &[LdBlock],
    names: &[Box<str>],
    geno: &GenotypeMatrix,
) -> Result<()> {
    let mut trait_name: Vec<Box<str>> = Vec::new();
    let mut round = Vec::new();
    let mut variant: Vec<Box<str>> = Vec::new();
    let mut cut = Vec::new();
    let mut theta = Vec::new();
    let mut se = Vec::new();
    let mut z = Vec::new();
    let mut z_wald = Vec::new();
    let mut weight = Vec::new();
    let mut alpha = Vec::new();
    let mut selectable = Vec::new();
    for f in fits {
        let (res, offset) = (&f.res, blocks[f.block].snp_start);
        for (l, st) in res.history.iter().enumerate() {
            let a = res.alpha.get(l);
            for j in 0..st.theta.len() {
                let aggregate = (0, st.theta[j], st.se[j], st.z[j], st.z_wald[j], 1.0);
                let cuts = (0..NUM_CUTS).map(|c| {
                    (
                        c as i32 + 1,
                        st.theta_cut[c][j],
                        st.se_cut[c][j],
                        st.z_cut[c][j],
                        f64::NAN,
                        st.w_cut[c][j],
                    )
                });
                for (c, t, s, zz, zw, wt) in std::iter::once(aggregate).chain(cuts) {
                    trait_name.push(names[f.trait_idx].clone());
                    round.push(l as i32 + 1);
                    variant.push(geno.snp_ids[offset + j].clone());
                    cut.push(c);
                    theta.push(t as f32);
                    se.push(s as f32);
                    z.push(zz as f32);
                    z_wald.push(zw as f32);
                    weight.push(wt as f32);
                    alpha.push(a.map_or(f32::NAN, |a| a[j] as f32));
                    selectable.push(st.selectable[j] as i32);
                }
            }
        }
    }
    write_table(
        path,
        &[
            ("trait".into(), Column::Str(&trait_name)),
            ("round".into(), Column::I32(&round)),
            ("variant".into(), Column::Str(&variant)),
            ("cut".into(), Column::I32(&cut)),
            ("theta".into(), Column::F32(&theta)),
            ("se".into(), Column::F32(&se)),
            ("z".into(), Column::F32(&z)),
            ("z_wald".into(), Column::F32(&z_wald)),
            ("w_abf".into(), Column::F32(&weight)),
            ("alpha".into(), Column::F32(&alpha)),
            ("selectable".into(), Column::I32(&selectable)),
        ],
    )?;
    info!("wrote {path}");
    Ok(())
}
