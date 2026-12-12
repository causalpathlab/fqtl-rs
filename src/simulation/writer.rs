//! Writers for a [`Simulation`]: phenotypes, covariates, ground truth,
//! genetic covariance, mediation tables, and GWAS / eQTL summary statistics.

use super::mediation::{split_discovery_replication, standardize_dvector};
use super::{stream, MediationSim, Simulation};
use crate::io::results::output_path;
use crate::io::text::{open_bgzf_writer, open_buf_writer, write_id_table};
use crate::linalg::dmatrix::subset_rows;
use crate::linalg::rand::mix_seed;
use crate::summary_stats::{
    ld_block::LdBlock,
    ld_score::compute_block_ld_scores,
    marginal_ols::{compute_block_sumstats, compute_yty_diagonal, SumstatRecord},
    writer::{EqtlSumstatWriter, LdScoreWriter, SnpWriterParams, SumstatWriter},
};
use anyhow::{ensure, Result};
use log::info;
use nalgebra::{DMatrix, DMatrixView, DVector};
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::io::Write;

/// `{iid, trait1..}` per individual.
pub fn write_pheno(path: &str, sim: &Simulation) -> Result<()> {
    write_id_table(path, &sim.geno.individual_ids, &sim.trait_names, &sim.pheno)
}

/// `{iid, q1.., conf1.., null1..}` per individual.
pub fn write_covar(path: &str, sim: &Simulation) -> Result<()> {
    write_id_table(path, &sim.geno.individual_ids, &sim.covar_names, &sim.covar)
}

/// One row per causal variant and trait it acts on, then one per variance
/// QTL and trait (`causal` 0, mode `vqtl`), in genome order:
/// `trait snp_id chr pos causal mode effect theta_cut1 theta_cut2`.
pub fn write_ground_truth(path: &str, sim: &Simulation) -> Result<()> {
    let g = &sim.geno;
    let mut rows: Vec<(usize, usize, String)> = Vec::new(); // (snp, trait, rest)
    for c in &sim.causal {
        rows.push((
            c.snp,
            c.trait_idx,
            format!(
                "1\t{}\t{}\t{}\t{}",
                c.mode.name(),
                c.effect,
                c.theta_cut[0],
                c.theta_cut[1]
            ),
        ));
    }
    for &v in &sim.vqtl {
        for t in 0..sim.trait_names.len() {
            rows.push((v, t, "0\tvqtl\t0\t0\t0".into()));
        }
    }
    rows.sort_by_key(|r| (r.0, r.1));
    let mut w = open_buf_writer(path)?;
    writeln!(
        w,
        "trait\tsnp_id\tchr\tpos\tcausal\tmode\teffect\ttheta_cut1\ttheta_cut2"
    )?;
    for (j, t, rest) in rows {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{rest}",
            sim.trait_names[t], g.snp_ids[j], g.chromosomes[j], g.positions[j]
        )?;
    }
    w.flush()?;
    info!("wrote {path}");
    Ok(())
}

/// The traits × traits genetic covariance of per-variant effects.
pub fn write_genetic_covariance(path: &str, sim: &Simulation) -> Result<()> {
    let names = &sim.trait_names;
    let mut w = open_buf_writer(path)?;
    writeln!(w, "trait\t{}", names.join("\t"))?;
    for (i, name) in names.iter().enumerate() {
        let row: Vec<String> = (0..names.len())
            .map(|j| sim.genetic_covariance[(i, j)].to_string())
            .collect();
        writeln!(w, "{name}\t{}", row.join("\t"))?;
    }
    w.flush()?;
    info!("wrote {path}");
    Ok(())
}

/// Mediation tables under `prefix`: `{prefix}.mediation_truth.tsv.gz` (one
/// row per eQTL variant and gene), `{prefix}.genes.bed.gz` (one row per
/// gene) and `{prefix}.expression.tsv.gz` (individuals × genes).
pub fn write_mediation(prefix: &str, sim: &Simulation) -> Result<()> {
    let Some(m) = &sim.mediation else {
        return Ok(());
    };
    let g = &sim.geno;
    let gene_ids = gene_ids(m);

    let mut rows: Vec<(usize, usize, f32)> = Vec::new(); // (snp, gene, alpha)
    for eff in &m.effects {
        for (&j, &alpha) in eff.eqtl_snp_indices.iter().zip(&eff.alpha) {
            rows.push((j, eff.gene_idx, alpha));
        }
    }
    rows.sort_by_key(|r| (g.positions[r.0], r.1));
    let path = output_path(prefix, "mediation_truth.tsv.gz");
    let mut w = open_buf_writer(&path)?;
    writeln!(
        w,
        "snp_id\tchr\tpos\tgene_id\trole\tobserved\talpha\tbeta\ttheta"
    )?;
    for (j, gi, alpha) in rows {
        let eff = &m.effects[gi];
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{alpha}\t{}\t{}",
            g.snp_ids[j],
            g.chromosomes[j],
            g.positions[j],
            gene_ids[gi],
            eff.role,
            eff.is_observed as u8,
            eff.beta,
            // + 0.0 writes a zero product as 0, not -0
            alpha * eff.beta + 0.0
        )?;
    }
    w.flush()?;
    info!("wrote {path}");

    let path = output_path(prefix, "genes.bed.gz");
    let mut w = open_bgzf_writer(&path)?;
    writeln!(
        w,
        "#chr\ttss\tgene_idx\tgene_id\tgene_name\trole\tis_observed\tbeta\tnum_cis_snps\tnum_eqtl_snps"
    )?;
    for eff in &m.effects {
        let gene = &m.genes.genes[eff.gene_idx];
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}",
            gene.chromosome,
            gene.tss,
            eff.gene_idx,
            gene_ids[eff.gene_idx],
            gene.gene_name.as_deref().unwrap_or("."),
            eff.role,
            eff.is_observed,
            eff.beta,
            eff.num_cis_snps,
            eff.eqtl_snp_indices.len(),
        )?;
    }
    w.finish()?;
    info!("wrote {path}");

    // observed genes only: an unobserved mediator's expression is hidden
    let observed: Vec<usize> = (m.effects.iter())
        .filter(|e| e.is_observed)
        .map(|e| e.gene_idx)
        .collect();
    let names: Vec<Box<str>> = observed.iter().map(|&gi| gene_ids[gi].clone()).collect();
    let n = g.num_individuals();
    let expr = DMatrix::from_fn(n, observed.len(), |i, k| {
        m.expression[observed[k]][i] as f64
    });
    write_id_table(
        &output_path(prefix, "expression.tsv.gz"),
        &g.individual_ids,
        &names,
        &expr,
    )
}

/// What summary statistics to write besides the GWAS of every trait.
#[derive(Debug, Clone, Default)]
pub struct SumstatOutputs {
    /// Also a GWAS of the individuals selected on collider-gene expression.
    pub collider: Option<ColliderSelection>,
    /// eQTL statistics from a discovery subset of this many individuals and
    /// its complement (winner's curse), instead of from everyone.
    pub num_discovery: Option<usize>,
    /// Discovery p-value at which an eQTL counts as selected (logged).
    pub eqtl_pvalue_threshold: f64,
    pub seed: u64,
}

/// Selection on a liability: the sum of standardized expression of
/// `num_conditioned` collider genes, keeping the individuals at or above its
/// `quantile`.
#[derive(Debug, Clone)]
pub struct ColliderSelection {
    pub num_conditioned: usize,
    pub quantile: f64,
}

/// Rows written per summary-statistics file.
#[derive(Debug, Clone, Default)]
pub struct SumstatCounts {
    pub collider_selected: Option<usize>,
    pub eqtl_selected: Option<usize>,
}

fn snp_params<'a>(sim: &'a Simulation, path: &'a str, n: usize) -> SnpWriterParams<'a> {
    let g = &sim.geno;
    SnpWriterParams {
        path,
        snp_ids: &g.snp_ids,
        chromosomes: &g.chromosomes,
        positions: &g.positions,
        allele1: &g.allele1,
        allele2: &g.allele2,
        num_individuals: n,
    }
}

/// GWAS of `y` on the genotypes of the individuals `rows` (all when
/// `None`), block by block in parallel batches written in block order; LD
/// scores too when `ld_writer` is given. Only the blocks in flight are
/// copied, and none when every individual is in.
fn write_gwas(
    x: &DMatrix<f32>,
    rows: Option<&[usize]>,
    y: &DMatrix<f32>,
    blocks: &[LdBlock],
    writer: &mut SumstatWriter,
    mut ld_writer: Option<&mut LdScoreWriter>,
) -> Result<()> {
    let yty = compute_yty_diagonal(y);
    let batch = 2 * rayon::current_num_threads();
    for chunk in blocks.chunks(batch) {
        let results: Vec<_> = chunk
            .par_iter()
            .map(|b| {
                let view = x.columns(b.snp_start, b.num_snps());
                let gathered = rows.map(|r| gather_rows(&view, r));
                let xb = gathered.as_ref().map_or(view, |m| m.as_view());
                let stats = compute_block_sumstats(xb, y, &yty, b.snp_start);
                let ld = ld_writer
                    .is_some()
                    .then(|| compute_block_ld_scores(&xb.clone_owned(), b.snp_start));
                (stats, ld)
            })
            .collect();
        for (stats, ld) in results {
            writer.write_block(&stats)?;
            if let (Some(w), Some(ld)) = (ld_writer.as_deref_mut(), ld) {
                w.write_block(&ld)?;
            }
        }
    }
    Ok(())
}

/// The rows `rows` of `x`, in that order.
fn gather_rows(x: &DMatrixView<f32>, rows: &[usize]) -> DMatrix<f32> {
    DMatrix::from_fn(rows.len(), x.ncols(), |i, j| x[(rows[i], j)])
}

/// One gene for [`eqtl_stats`]: its cis variants (ascending) and expression.
struct EqtlGene<'a> {
    cis: &'a [usize],
    expression: &'a DVector<f32>,
}

/// Each gene's statistics at its cis variants, in the individuals `rows`
/// (all when `None`): one list per gene, in variant order. Variants go in
/// runs of a few hundred, each regressed on every gene whose cis window
/// reaches it, so memory stays a run's, whatever the window.
fn eqtl_stats(
    geno: &DMatrix<f32>,
    genes: &[EqtlGene],
    rows: Option<&[usize]>,
) -> Vec<Vec<SumstatRecord>> {
    const RUN: usize = 256;
    let p = geno.ncols();
    let n = rows.map_or(geno.nrows(), <[usize]>::len);
    let runs: Vec<_> = (0..p).step_by(RUN).map(|s| s..(s + RUN).min(p)).collect();
    let per_run: Vec<Vec<(usize, Vec<SumstatRecord>)>> = runs
        .par_iter()
        .map(|run| {
            // genes with a cis variant in this run
            let members: Vec<usize> = (0..genes.len())
                .filter(|&k| {
                    let c = genes[k].cis;
                    c.get(c.partition_point(|&j| j < run.start))
                        .is_some_and(|&j| j < run.end)
                })
                .collect();
            if members.is_empty() {
                return Vec::new();
            }
            let view = geno.columns(run.start, run.len());
            let gathered = rows.map(|r| gather_rows(&view, r));
            let x = gathered.as_ref().map_or(view, |m| m.as_view());
            let e = DMatrix::from_fn(n, members.len(), |i, k| {
                genes[members[k]].expression[rows.map_or(i, |r| r[i])]
            });
            let mut out = vec![Vec::new(); members.len()];
            for rec in compute_block_sumstats(x, &e, &compute_yty_diagonal(&e), run.start) {
                let k = rec.trait_idx;
                if genes[members[k]].cis.binary_search(&rec.snp_idx).is_ok() {
                    out[k].push(SumstatRecord {
                        trait_idx: 0,
                        ..rec
                    });
                }
            }
            members.into_iter().zip(out).collect()
        })
        .collect();
    let mut stats = vec![Vec::new(); genes.len()];
    for (k, recs) in per_run.into_iter().flatten() {
        stats[k].extend(recs);
    }
    stats
}

impl SumstatOutputs {
    /// Check the outputs asked for fit `sim`, before anything is written.
    pub fn check(&self, sim: &Simulation) -> Result<()> {
        let n = sim.geno.num_individuals();
        let num_colliders = (sim.mediation.iter())
            .flat_map(|m| &m.effects)
            .filter(|e| e.is_collider())
            .count();
        if let Some(sel) = &self.collider {
            let k = sel.num_conditioned;
            ensure!(
                k > 0 && k <= num_colliders,
                "collider selection conditions on {k} collider gene(s); there are {num_colliders}"
            );
        }
        if let Some(d) = self.num_discovery {
            ensure!(
                d >= 3 && d + 3 <= n,
                "the discovery and replication sets need 3 individuals or more each: \
                 {d} of {n} in discovery"
            );
        }
        Ok(())
    }
}

/// The individuals kept by `sel`: at or above the liability's quantile.
fn select_on_colliders(m: &MediationSim, sel: &ColliderSelection, seed: u64) -> Vec<usize> {
    let mut colliders: Vec<usize> = (m.effects.iter())
        .filter(|e| e.is_collider())
        .map(|e| e.gene_idx)
        .collect();
    colliders.shuffle(&mut stream(seed, stream::COLLIDERS));
    let n = m.expression.first().map_or(0, |e| e.len());
    let mut liability = DVector::<f32>::zeros(n);
    for &gi in &colliders[..sel.num_conditioned] {
        liability += standardize_dvector(&m.expression[gi]);
    }
    let mut sorted: Vec<f32> = liability.iter().copied().collect();
    let at = ((sel.quantile * n as f64).floor() as usize).min(n.saturating_sub(1));
    sorted.select_nth_unstable_by(at, |a, b| a.total_cmp(b));
    let threshold = sorted[at];
    (0..n).filter(|&i| liability[i] >= threshold).collect()
}

/// Summary statistics under `prefix`: `{prefix}.sumstats.bed.gz` (every
/// trait) and `{prefix}.ld_scores.bed.gz`; with mediation, the eQTL
/// statistics of observed genes and, if asked, the collider-biased GWAS.
pub fn write_sumstats(
    prefix: &str,
    sim: &Simulation,
    outputs: &SumstatOutputs,
) -> Result<SumstatCounts> {
    outputs.check(sim)?;
    let g = &sim.geno;
    let n = g.num_individuals();
    let y = sim.pheno.map(|v| v as f32);
    let mut counts = SumstatCounts::default();

    let path = output_path(prefix, "sumstats.bed.gz");
    let mut writer = SumstatWriter::new(&snp_params(sim, &path, n), &sim.trait_names)?;
    let ld_path = output_path(prefix, "ld_scores.bed.gz");
    let mut ld_writer = LdScoreWriter::new(&ld_path, &g.snp_ids, &g.chromosomes, &g.positions)?;
    let ld = Some(&mut ld_writer);
    write_gwas(&g.genotypes, None, &y, &sim.blocks, &mut writer, ld)?;
    writer.finish()?;
    ld_writer.finish()?;
    info!("wrote {path} and {ld_path}");

    let Some(m) = &sim.mediation else {
        return Ok(counts);
    };

    if let Some(sel) = &outputs.collider {
        let keep = select_on_colliders(m, sel, outputs.seed);
        info!(
            "collider selection on {} gene(s): {} of {n} individuals kept",
            sel.num_conditioned,
            keep.len()
        );
        let path = output_path(prefix, "collider_biased.sumstats.bed.gz");
        let mut writer = SumstatWriter::new(&snp_params(sim, &path, keep.len()), &sim.trait_names)?;
        let ys = subset_rows(&y, keep.iter().copied())?;
        write_gwas(
            &g.genotypes,
            Some(&keep),
            &ys,
            &sim.blocks,
            &mut writer,
            None,
        )?;
        writer.finish()?;
        counts.collider_selected = Some(keep.len());
        info!("wrote {path}");
    }

    // observed genes with an eQTL and cis variants
    let gene_ids = gene_ids(m);
    let (observed, cis): (Vec<usize>, Vec<Vec<usize>>) = (m.effects.iter())
        .filter(|e| e.is_observed && !e.eqtl_snp_indices.is_empty())
        .map(|e| {
            let cis = m
                .genes
                .cis_snp_indices(e.gene_idx, &g.positions, &g.chromosomes);
            (e.gene_idx, cis)
        })
        .filter(|(_, cis)| !cis.is_empty())
        .unzip();
    let genes: Vec<EqtlGene> = (observed.iter().zip(&cis))
        .map(|(&gi, cis)| EqtlGene {
            cis,
            expression: &m.expression[gi],
        })
        .collect();
    // everyone, or a discovery set and its replication
    let sets: Vec<(&str, Option<Vec<usize>>)> = match outputs.num_discovery {
        None => vec![("eqtl", None)],
        Some(d) => {
            let seed = mix_seed(outputs.seed, stream::DISCOVERY);
            let (disc, rep) = split_discovery_replication(n, d, seed);
            vec![
                ("eqtl.discovery", Some(disc)),
                ("eqtl.replication", Some(rep)),
            ]
        }
    };
    for (k, (name, rows)) in sets.iter().enumerate() {
        let path = output_path(prefix, &format!("{name}.sumstats.bed.gz"));
        let num_rows = rows.as_ref().map_or(n, Vec::len);
        let mut w = EqtlSumstatWriter::new(&snp_params(sim, &path, num_rows))?;
        let stats = eqtl_stats(&g.genotypes, &genes, rows.as_deref());
        for (&gi, s) in observed.iter().zip(&stats) {
            w.write_gene_block(s, gi, &gene_ids[gi])?;
        }
        w.finish()?;
        if outputs.num_discovery.is_some() && k == 0 {
            let p = outputs.eqtl_pvalue_threshold;
            let selected = stats.iter().flatten().filter(|r| r.pvalue < p).count();
            counts.eqtl_selected = Some(selected);
            info!("wrote {path}: {selected} eQTLs at p < {p}");
        } else {
            info!("wrote {path}");
        }
    }
    Ok(counts)
}

/// Gene ids, by gene index.
fn gene_ids(m: &MediationSim) -> Vec<Box<str>> {
    (m.genes.genes.iter())
        .map(|gene| gene.gene_id.to_string().into())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn eqtl_statistics_by_runs_equal_each_genes_own() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let (n, p) = (60, 700);
        let geno = DMatrix::from_fn(n, p, |_, _| rng.random_range(0..3) as f32);
        let expression: Vec<DVector<f32>> = (0..4)
            .map(|_| DVector::from_fn(n, |_, _| rng.random::<f32>()))
            .collect();
        // windows within one run, across runs, and empty; gene 2 not observed
        let cis = [
            (10..40).collect::<Vec<_>>(),
            (200..520).collect(),
            vec![],
            (500..700).step_by(3).collect(),
        ];
        let genes = [0, 1, 3];
        let rows: Vec<usize> = (0..n).filter(|i| i % 4 != 0).collect();
        let input: Vec<EqtlGene> = (genes.iter())
            .map(|&gi| EqtlGene {
                cis: &cis[gi],
                expression: &expression[gi],
            })
            .collect();
        let stats = eqtl_stats(&geno, &input, Some(&rows));
        let everyone = eqtl_stats(&geno, &input, None);
        for ((&gi, got), all) in genes.iter().zip(&stats).zip(&everyone) {
            let x = DMatrix::from_fn(rows.len(), cis[gi].len(), |i, j| {
                geno[(rows[i], cis[gi][j])]
            });
            let e = DMatrix::from_fn(rows.len(), 1, |i, _| expression[gi][rows[i]]);
            let want = compute_block_sumstats(x.as_view(), &e, &compute_yty_diagonal(&e), 0);
            assert_eq!(all.len(), cis[gi].len());
            assert_eq!(got.len(), want.len(), "gene {gi}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.snp_idx, cis[gi][w.snp_idx]);
                assert_eq!(g.trait_idx, 0);
                assert!((g.z - w.z).abs() < 1e-4, "gene {gi}: {} vs {}", g.z, w.z);
            }
        }
    }
}
