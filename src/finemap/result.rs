//! Per-block fine-mapping results: one fit of a block's traits, and the
//! traits it was fitted for.

use crate::stats::CredibleSet;
use crate::summary_stats::ld_block::LdBlock;
use nalgebra::DMatrix;

/// Result from fitting a single block (shared by IBSS and MCMC).
#[derive(Debug)]
pub struct BlockFitResult {
    /// Per-(SNP, trait) posterior inclusion probabilities, shape (p, k).
    pub pip: DMatrix<f32>,
    /// Posterior mean effect sizes, shape (p, k).
    pub posterior_mean: DMatrix<f32>,
    /// Posterior std of effect sizes, shape (p, k).
    pub posterior_se: DMatrix<f32>,
    /// Diagnostic score (mean ELBO over the fitted traits for IBSS, NaN for
    /// MCMC).
    pub avg_elbo: f32,
    /// Per trait column, its credible sets over the block's variants; none for
    /// a column not fitted.
    pub credible_sets: Vec<Vec<CredibleSet>>,
}

impl BlockFitResult {
    /// All-zero results for `p` variants and `k` traits.
    pub fn zeros(p: usize, k: usize, avg_elbo: f32) -> Self {
        Self {
            pip: DMatrix::zeros(p, k),
            posterior_mean: DMatrix::zeros(p, k),
            posterior_se: DMatrix::zeros(p, k),
            avg_elbo,
            credible_sets: vec![Vec::new(); k],
        }
    }

    /// Write `sub`, fitted on some of the block's variants and traits, into
    /// those rows (`variants[r]` for its row `r`) and columns (`traits[c]`
    /// for its column `c`); credible-set members are renumbered the same way.
    /// The ELBO is left to the caller.
    pub fn absorb(&mut self, sub: BlockFitResult, variants: &[usize], traits: &[usize]) {
        for (c, &t) in traits.iter().enumerate() {
            for (r, &j) in variants.iter().enumerate() {
                self.pip[(j, t)] = sub.pip[(r, c)];
                self.posterior_mean[(j, t)] = sub.posterior_mean[(r, c)];
                self.posterior_se[(j, t)] = sub.posterior_se[(r, c)];
            }
        }
        for (&t, sets) in traits.iter().zip(sub.credible_sets) {
            self.credible_sets[t] = sets
                .into_iter()
                .map(|s| CredibleSet {
                    effect: s.effect,
                    members: s
                        .members
                        .into_iter()
                        .map(|(j, a)| (variants[j], a))
                        .collect(),
                })
                .collect();
        }
    }
}

/// The mean ELBO over the traits fitted in a block's sub-fits: add each
/// sub-fit's mean with its count; NaN when nothing was fitted.
#[derive(Default)]
pub struct ElboMean {
    sum: f32,
    count: usize,
}

impl ElboMean {
    /// Add a sub-fit's mean ELBO over `count` fitted traits.
    pub fn add(&mut self, mean: f32, count: usize) {
        if count > 0 {
            self.sum += mean * count as f32;
            self.count += count;
        }
    }

    /// The mean so far (NaN if nothing was fitted).
    pub fn mean(&self) -> f32 {
        match self.count {
            0 => f32::NAN,
            n => self.sum / n as f32,
        }
    }
}

/// One block's results for the traits fitted there; column `c` of every
/// matrix is trait `traits[c]`. The shape every fine-mapping command writes.
pub struct BlockTraitFit {
    /// Trait indices.
    pub traits: Vec<usize>,
    pub fit: BlockFitResult,
    /// Marginal z-scores, shape (block variants, traits).
    pub z: DMatrix<f32>,
    /// Method-specific columns, each of shape (block variants, traits).
    pub extra: Vec<DMatrix<f32>>,
}

impl BlockTraitFit {
    /// A fit without extra columns.
    pub fn new(traits: Vec<usize>, fit: BlockFitResult, z: DMatrix<f32>) -> Self {
        Self {
            traits,
            fit,
            z,
            extra: Vec::new(),
        }
    }

    /// The traits with a z-score in `block` out of a result over every trait.
    pub fn observed(result: &BlockFitResult, block: &LdBlock, zscores: &DMatrix<f32>) -> Self {
        let z_block = zscores.rows(block.snp_start, block.num_snps());
        let traits = observed_traits(&z_block);
        let pick = |m: &DMatrix<f32>| m.select_columns(&traits);
        Self::new(
            traits.clone(),
            BlockFitResult {
                pip: pick(&result.pip),
                posterior_mean: pick(&result.posterior_mean),
                posterior_se: pick(&result.posterior_se),
                avg_elbo: result.avg_elbo,
                credible_sets: traits
                    .iter()
                    .map(|&t| result.credible_sets[t].clone())
                    .collect(),
            },
            z_block.select_columns(&traits),
        )
    }
}

/// The columns of `z` (a block's z-scores) with at least one observed value.
pub fn observed_traits<S: nalgebra::RawStorage<f32, nalgebra::Dyn, nalgebra::Dyn>>(
    z: &nalgebra::Matrix<f32, nalgebra::Dyn, nalgebra::Dyn, S>,
) -> Vec<usize> {
    (0..z.ncols())
        .filter(|&k| z.column(k).iter().any(|v| !v.is_nan()))
        .collect()
}

/// [`BlockTraitFit::observed`] for every block of an RSS run.
pub fn observed_results(
    results: &[(usize, BlockFitResult)],
    blocks: &[LdBlock],
    zscores: &DMatrix<f32>,
) -> Vec<(usize, BlockTraitFit)> {
    results
        .iter()
        .map(|(b, r)| (*b, BlockTraitFit::observed(r, &blocks[*b], zscores)))
        .collect()
}
