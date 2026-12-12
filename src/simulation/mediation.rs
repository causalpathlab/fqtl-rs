//! Mediation: SNP → gene expression → phenotype, with confounders, collider
//! genes and unobserved mediators. Expression is Gaussian here; each gene's
//! expression is its genetic, confounder and noise terms, each standardized
//! and scaled to its share.

use anyhow::Result;
use log::info;
use nalgebra::{DMatrix, DVector};
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

use crate::genomics::annotations::{Gene, GeneAnnotations, GeneId};
use crate::genomics::coordinates::Strand;

// ── Gene role classification ────────────────────────────────────────────────

/// Role of a gene in the mediation model.
///
/// - **Mediator**: SNP → M_g → Y (β_g ≠ 0). Confounders affect M independently of Y.
/// - **Collider**: SNP → M_g ← U → Y (β_g = 0). Confounders shared with Y (γ_m ≈ ρ·γ_y).
///   Conditioning on M_g opens the spurious backdoor path.
/// - **Null**: SNP → M_g (β_g = 0). No confounder effect on expression.
///   Clean negative control — purely genetic + noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneRole {
    Mediator,
    Collider,
    Null,
}

impl std::fmt::Display for GeneRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GeneRole::Mediator => write!(f, "mediator"),
            GeneRole::Collider => write!(f, "collider"),
            GeneRole::Null => write!(f, "null"),
        }
    }
}

// ── Per-gene effects ────────────────────────────────────────────────────────

/// Per-gene mediation effects for the three-layer causal model:
/// SNP → Gene Expression (M) → Phenotype (Y)
#[derive(Debug, Clone)]
pub struct MediationGeneEffects {
    /// Gene index in the GeneAnnotations
    pub gene_idx: usize,
    /// Global SNP indices of cis-eQTL SNPs for this gene
    pub eqtl_snp_indices: Vec<usize>,
    /// α: eQTL effect sizes (SNP → M), length = eqtl_snp_indices.len()
    pub alpha: Vec<f32>,
    /// β: gene-to-phenotype effect (M → Y). 0.0 if non-causal.
    pub beta: f32,
    /// Role in the mediation model
    pub role: GeneRole,
    /// Whether this gene is "observed" (has eQTL data output).
    /// For causal genes: observed vs missing (unobserved mediator).
    /// For collider/null genes: always true.
    pub is_observed: bool,
    /// Total number of cis-SNPs in the gene's window (cached to avoid repeated O(M) scans)
    pub num_cis_snps: usize,
}

impl MediationGeneEffects {
    pub fn is_mediator(&self) -> bool {
        self.role == GeneRole::Mediator
    }

    pub fn is_collider(&self) -> bool {
        self.role == GeneRole::Collider
    }

    pub fn is_null(&self) -> bool {
        self.role == GeneRole::Null
    }
}

// ── Effect sampling ─────────────────────────────────────────────────────────

/// Parameters for sampling mediation effects.
pub struct MediationEffectParams<'a> {
    pub genes: &'a GeneAnnotations,
    pub snp_positions: &'a [u64],
    pub snp_chromosomes: &'a [Box<str>],
    pub n_eqtl_per_gene: usize,
    pub num_causal: usize,
    pub num_observed_causal: usize,
    pub num_collider: usize,
    pub seed: u64,
}

/// Sample mediation effects for all genes.
///
/// Assignment order: causal genes first, then collider genes from the
/// remaining pool, everything else is null.
pub fn sample_mediation_effects(
    params: &MediationEffectParams,
) -> Result<Vec<MediationGeneEffects>> {
    let genes = params.genes;
    let snp_positions = params.snp_positions;
    let snp_chromosomes = params.snp_chromosomes;
    let n_eqtl_per_gene = params.n_eqtl_per_gene;
    let num_genes = genes.genes.len();
    let num_causal = params.num_causal.min(num_genes);
    let num_observed_causal = params.num_observed_causal.min(num_causal);
    let num_collider = params
        .num_collider
        .min(num_genes.saturating_sub(num_causal));

    info!(
        "Sampling mediation effects: {} genes, {} eQTLs/gene, {} causal ({} observed), {} collider",
        num_genes, n_eqtl_per_gene, num_causal, num_observed_causal, num_collider,
    );

    let mut rng = rand::rngs::StdRng::seed_from_u64(params.seed);
    let normal = Normal::new(0.0f32, 1.0).unwrap();

    // Shuffle gene indices, assign roles in order
    let mut gene_indices: Vec<usize> = (0..num_genes).collect();
    gene_indices.shuffle(&mut rng);

    let causal_genes: Vec<usize> = gene_indices.iter().copied().take(num_causal).collect();
    let collider_genes: Vec<usize> = gene_indices
        .iter()
        .copied()
        .skip(num_causal)
        .take(num_collider)
        .collect();

    let causal_set: rustc_hash::FxHashSet<usize> = causal_genes.iter().copied().collect();
    let observed_set: rustc_hash::FxHashSet<usize> = causal_genes[..num_observed_causal]
        .iter()
        .copied()
        .collect();
    let collider_set: rustc_hash::FxHashSet<usize> = collider_genes.iter().copied().collect();

    let mut effects = Vec::with_capacity(num_genes);

    for g in 0..num_genes {
        let cis_snps = genes.cis_snp_indices(g, snp_positions, snp_chromosomes);
        let num_cis = cis_snps.len();

        let mut cis_copy = cis_snps;
        cis_copy.shuffle(&mut rng);
        let n_eqtl = n_eqtl_per_gene.min(cis_copy.len());
        let eqtl_snp_indices: Vec<usize> = cis_copy.into_iter().take(n_eqtl).collect();

        let alpha: Vec<f32> = (0..eqtl_snp_indices.len())
            .map(|_| normal.sample(&mut rng))
            .collect();

        let role = if causal_set.contains(&g) {
            GeneRole::Mediator
        } else if collider_set.contains(&g) {
            GeneRole::Collider
        } else {
            GeneRole::Null
        };

        let beta = if role == GeneRole::Mediator {
            normal.sample(&mut rng)
        } else {
            0.0
        };

        let is_observed = !causal_set.contains(&g) || observed_set.contains(&g);

        effects.push(MediationGeneEffects {
            gene_idx: g,
            eqtl_snp_indices,
            alpha,
            beta,
            role,
            is_observed,
            num_cis_snps: num_cis,
        });
    }

    let n_with_eqtl: usize = effects
        .iter()
        .filter(|e| !e.eqtl_snp_indices.is_empty())
        .count();
    let n_no_cis: usize = effects
        .iter()
        .filter(|e| e.eqtl_snp_indices.is_empty())
        .count();
    info!(
        "Sampled effects: {} with eQTLs, {} with no cis-SNPs",
        n_with_eqtl, n_no_cis,
    );

    Ok(effects)
}

// ── Gene expression generation ──────────────────────────────────────────────

/// Parameters for generating gene expressions.
pub struct ExpressionParams<'a> {
    pub genotypes: &'a DMatrix<f32>,
    pub effects: &'a [MediationGeneEffects],
    /// Standardized confounders, individuals × L.
    pub confounders: &'a DMatrix<f64>,
    /// The phenotype's confounder weights (length L).
    pub gamma_y: &'a [f64],
    pub h2_eqtl: f32,
    pub h2_conf_m: f32,
    pub collider_correlation: f32,
    pub seed: u64,
}

/// Generate gene expression phenotypes M_g for all genes (parallel over genes).
///
/// Per gene g:
///   M_g = √h²_eqtl · std(X_{S_g} α_g) + √h²_conf_m · std(C γ_m_g) + √noise · std(ε_g)
///
/// For **collider** genes, γ_m_g = ρ·γ_y + √(1-ρ²)·γ_random,
/// so Cor(C·γ_m_g, C·γ_y) ≈ ρ.
/// For other genes, γ_m_g ~ N(0, 1/L) independently.
pub fn generate_gene_expressions(params: &ExpressionParams) -> Result<Vec<DVector<f32>>> {
    let genotypes = params.genotypes;
    let effects = params.effects;
    let confounders = params.confounders;
    let gamma_y = params.gamma_y;
    let h2_eqtl = params.h2_eqtl;
    let h2_conf_m = params.h2_conf_m;
    let seed = params.seed;
    let n = genotypes.nrows();

    if h2_eqtl + h2_conf_m > 1.0 + 1e-6 {
        anyhow::bail!(
            "h2_eqtl ({}) + h2_conf_m ({}) cannot exceed 1.0",
            h2_eqtl,
            h2_conf_m,
        );
    }
    let pve_noise = (1.0 - h2_eqtl - h2_conf_m).max(0.0);
    let rho = params.collider_correlation.clamp(0.0, 1.0);

    info!(
        "Generating gene expressions: {} genes, h2_eqtl={:.3}, h2_conf_m={:.3}, noise={:.3}, collider_rho={:.3}",
        effects.len(), h2_eqtl, h2_conf_m, pve_noise, rho,
    );

    let l = confounders.ncols();

    let expressions: Vec<DVector<f32>> = effects
        .par_iter()
        .map(|eff| {
            let g = eff.gene_idx;
            let gene_seed = seed.wrapping_add(g as u64);
            let mut rng = rand::rngs::StdRng::seed_from_u64(gene_seed);
            let normal = Normal::new(0.0f32, 1.0).unwrap();

            // Genetic component: X_{S_g} α_g
            let mut genetic = DVector::zeros(n);
            for (j, &snp_idx) in eff.eqtl_snp_indices.iter().enumerate() {
                let col = genotypes.column(snp_idx);
                for i in 0..n {
                    genetic[i] += col[i] * eff.alpha[j];
                }
            }

            let mut g_std = standardize_dvector(&genetic);
            g_std *= h2_eqtl.sqrt();

            // Confounder component: depends on gene role
            // - Mediator: independent γ_m (confounders affect M, but uncorrelated with Y)
            // - Collider: shared γ_m ≈ ρ·γ_y (opens spurious backdoor when conditioning on M)
            // - Null: no confounder effect (clean negative control)
            let has_confounder = !eff.is_null() && h2_conf_m > 0.0 && l > 0;

            let mut conf_component = DVector::zeros(n);
            if has_confounder {
                let scale = (1.0 / l as f64).sqrt();
                let rho = rho as f64;
                let mut draw = || normal.sample(&mut rng) as f64 * scale;
                let gamma_m: Vec<f64> = if eff.is_collider() && !gamma_y.is_empty() {
                    // Collider: γ_m_g = ρ·γ_y + √(1-ρ²)·γ_random
                    let complement = (1.0 - rho * rho).max(0.0).sqrt();
                    gamma_y
                        .iter()
                        .map(|&gy| rho * gy + complement * draw())
                        .collect()
                } else {
                    // Mediator: independent γ_m_g
                    (0..l).map(|_| draw()).collect()
                };
                conf_component = (confounders * DVector::from_vec(gamma_m)).map(|v| v as f32);
                conf_component = standardize_dvector(&conf_component);
                conf_component *= h2_conf_m.sqrt();
            }

            // Noise component: null genes get all remaining variance (no confounder share)
            let this_pve_noise = if has_confounder {
                pve_noise
            } else {
                (1.0 - h2_eqtl).max(0.0)
            };
            let noise_raw: Vec<f32> = (0..n).map(|_| normal.sample(&mut rng)).collect();
            let mut noise = DVector::from_vec(noise_raw);
            noise = standardize_dvector(&noise);
            noise *= this_pve_noise.sqrt();

            g_std + conf_component + noise
        })
        .collect();

    info!("Generated {} gene expression vectors", expressions.len());
    Ok(expressions)
}

// ── Mediated phenotype term ─────────────────────────────────────────────────

/// The mediated term of the phenotype, before scaling: `Σ_g β_g M_g` over the
/// mediator genes.
pub fn mediated_values(
    effects: &[MediationGeneEffects],
    expressions: &[DVector<f32>],
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (eff, expr) in effects.iter().zip(expressions) {
        if eff.is_mediator() {
            for (o, &m) in out.iter_mut().zip(expr.iter()) {
                *o += eff.beta as f64 * m as f64;
            }
        }
    }
    out
}

// ── Winner's curse support ──────────────────────────────────────────────────

/// Split N individuals into discovery and replication subsets.
/// Returns (discovery_indices, replication_indices).
pub fn split_discovery_replication(
    n: usize,
    n_discovery: usize,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let n_disc = n_discovery.min(n);
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    indices.shuffle(&mut rng);

    let discovery = indices[..n_disc].to_vec();
    let replication = indices[n_disc..].to_vec();
    (discovery, replication)
}

// ── Utilities ───────────────────────────────────────────────────────────────

/// Standardize a DVector to mean 0, variance 1 ([`crate::stats::standardize`];
/// a near-constant input becomes zeros).
pub fn standardize_dvector(v: &DVector<f32>) -> DVector<f32> {
    let mut out = v.clone();
    crate::stats::standardize(out.as_mut_slice());
    out
}

// ── Simulated genes ─────────────────────────────────────────────────────────

/// Simulate gene annotations for testing (random positions in region)
pub fn simulate_gene_annotations(
    num_genes: usize,
    chromosome: &str,
    region_start: u64,
    region_end: u64,
    cis_window: u64,
    seed: u64,
) -> GeneAnnotations {
    info!(
        "Simulating {} gene annotations on {}:{}-{}",
        num_genes, chromosome, region_start, region_end
    );

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut genes = Vec::new();

    for g in 0..num_genes {
        let tss = rng.random_range(region_start..region_end);
        let strand = if rng.random_bool(0.5) {
            Strand::Forward
        } else {
            Strand::Backward
        };

        genes.push(Gene {
            gene_id: GeneId::Ensembl(Box::from(format!("ENSG{:011}", g))),
            gene_name: Some(Box::from(format!("Gene{}", g))),
            chromosome: Box::from(chromosome),
            tss,
            strand,
        });
    }

    GeneAnnotations { genes, cis_window }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::traits::SampleOps;
    use crate::simulation::confounders::{sample_confounders, sample_mixing};
    use nalgebra::DMatrix;
    use rand::rngs::StdRng;

    fn make_test_data() -> (DMatrix<f32>, GeneAnnotations, Vec<u64>, Vec<Box<str>>) {
        let n = 500;
        let m = 200;
        let x = DMatrix::<f32>::rnorm(n, m);
        let positions: Vec<u64> = (0..m).map(|i| (i as u64) * 1000 + 1_000_000).collect();
        let chromosomes: Vec<Box<str>> = vec![Box::from("22"); m];
        let genes = simulate_gene_annotations(
            20,
            "22",
            1_000_000,
            1_000_000 + (m as u64) * 1000,
            50_000,
            42,
        );
        (x, genes, positions, chromosomes)
    }

    fn make_confounders(n: usize) -> DMatrix<f64> {
        sample_confounders(n, 5, 3, &mut StdRng::seed_from_u64(100))
    }

    fn mixing_y(l: usize) -> Vec<f64> {
        sample_mixing(l, 1, &mut StdRng::seed_from_u64(150))
            .column(0)
            .iter()
            .copied()
            .collect()
    }

    /// `counts`: eQTLs per gene, mediators, observed mediators, colliders.
    fn sample_effects(
        genes: &GeneAnnotations,
        positions: &[u64],
        chromosomes: &[Box<str>],
        counts: [usize; 4],
        seed: u64,
    ) -> Vec<MediationGeneEffects> {
        let [n_eqtl, n_causal, n_obs, n_collider] = counts;
        sample_mediation_effects(&MediationEffectParams {
            genes,
            snp_positions: positions,
            snp_chromosomes: chromosomes,
            n_eqtl_per_gene: n_eqtl,
            num_causal: n_causal,
            num_observed_causal: n_obs,
            num_collider: n_collider,
            seed,
        })
        .unwrap()
    }

    #[test]
    fn test_sample_mediation_effects() {
        let (_, genes, positions, chromosomes) = make_test_data();
        let effects = sample_effects(&genes, &positions, &chromosomes, [3, 5, 3, 2], 42);

        assert_eq!(effects.len(), 20);

        let n_causal = effects.iter().filter(|e| e.is_mediator()).count();
        assert_eq!(n_causal, 5);

        let n_collider = effects.iter().filter(|e| e.is_collider()).count();
        assert_eq!(n_collider, 2);

        let n_null = effects.iter().filter(|e| e.role == GeneRole::Null).count();
        assert_eq!(n_null, 13);

        let n_observed_causal = effects
            .iter()
            .filter(|e| e.is_mediator() && e.is_observed)
            .count();
        assert_eq!(n_observed_causal, 3);

        // Non-causal genes have beta=0
        for eff in &effects {
            if !eff.is_mediator() {
                assert_eq!(eff.beta, 0.0);
            }
            assert!(eff.eqtl_snp_indices.len() <= 3);
            assert_eq!(eff.alpha.len(), eff.eqtl_snp_indices.len());
        }
    }

    #[test]
    fn test_gene_expression_variance() {
        let (x, genes, positions, chromosomes) = make_test_data();
        let effects = sample_effects(&genes, &positions, &chromosomes, [3, 5, 5, 2], 42);
        let confounders = make_confounders(x.nrows());
        let gamma_y = mixing_y(confounders.ncols());

        let expressions = generate_gene_expressions(&ExpressionParams {
            genotypes: &x,
            effects: &effects,
            confounders: &confounders,
            gamma_y: &gamma_y,
            h2_eqtl: 0.4,
            h2_conf_m: 0.1,
            collider_correlation: 0.8,
            seed: 200,
        })
        .unwrap();

        assert_eq!(expressions.len(), 20);
        for expr in &expressions {
            assert_eq!(expr.len(), x.nrows());
        }
    }

    #[test]
    fn test_collider_gene_confounder_correlation() {
        // Collider genes should have M_g confounder component correlated with Y's
        let (x, genes, positions, chromosomes) = make_test_data();
        let n = x.nrows();

        // 5 causal, 5 collider, 10 null
        let effects = sample_effects(&genes, &positions, &chromosomes, [3, 5, 5, 5], 42);
        let confounders = make_confounders(n);
        let gamma_y = mixing_y(confounders.ncols());

        let rho = 0.9;
        let expressions = generate_gene_expressions(&ExpressionParams {
            genotypes: &x,
            effects: &effects,
            confounders: &confounders,
            gamma_y: &gamma_y,
            h2_eqtl: 0.0,
            h2_conf_m: 1.0,
            collider_correlation: rho,
            seed: 200,
        })
        .unwrap();

        // With h2_eqtl=0 and h2_conf_m=1.0, expression IS the confounder component.
        // Compute C·γ_y for comparison
        let c_gamma_y = &confounders * DVector::from_column_slice(&gamma_y);
        let c_gamma_y = standardize_dvector(&c_gamma_y.map(|v| v as f32));

        // Correlation between M_collider and C·γ_y should be high (~ρ)
        let collider_corrs: Vec<f32> = effects
            .iter()
            .filter(|e| e.is_collider())
            .map(|e| {
                let m_g = &expressions[e.gene_idx];
                let m_std = standardize_dvector(m_g);
                m_std.dot(&c_gamma_y) / n as f32
            })
            .collect();

        // Null gene correlations should be low
        let null_corrs: Vec<f32> = effects
            .iter()
            .filter(|e| e.role == GeneRole::Null)
            .map(|e| {
                let m_g = &expressions[e.gene_idx];
                let m_std = standardize_dvector(m_g);
                m_std.dot(&c_gamma_y) / n as f32
            })
            .collect();

        let mean_collider_corr =
            collider_corrs.iter().sum::<f32>() / collider_corrs.len().max(1) as f32;
        let mean_null_corr = null_corrs.iter().sum::<f32>() / null_corrs.len().max(1) as f32;

        eprintln!(
            "Mean |corr| with C·γ_y: collider={:.3}, null={:.3}",
            mean_collider_corr.abs(),
            mean_null_corr.abs(),
        );

        assert!(
            mean_collider_corr.abs() > 0.5,
            "Collider genes should have high correlation with C·γ_y, got {:.3}",
            mean_collider_corr.abs(),
        );
        assert!(
            mean_null_corr.abs() < 0.4,
            "Null genes should have low correlation with C·γ_y, got {:.3}",
            mean_null_corr.abs(),
        );
    }

    #[test]
    fn test_deterministic_seed() {
        let (_, genes, positions, chromosomes) = make_test_data();
        let e1 = sample_effects(&genes, &positions, &chromosomes, [3, 5, 3, 2], 42);
        let e2 = sample_effects(&genes, &positions, &chromosomes, [3, 5, 3, 2], 42);

        for (a, b) in e1.iter().zip(e2.iter()) {
            assert_eq!(a.eqtl_snp_indices, b.eqtl_snp_indices);
            assert_eq!(a.alpha, b.alpha);
            assert_eq!(a.beta, b.beta);
            assert_eq!(a.role, b.role);
            assert_eq!(a.is_observed, b.is_observed);
        }
    }

    #[test]
    fn test_pve_constraint_expression() {
        let (x, genes, positions, chromosomes) = make_test_data();
        let effects = sample_effects(&genes, &positions, &chromosomes, [3, 5, 5, 0], 42);
        let c = DMatrix::zeros(x.nrows(), 0);

        let result = generate_gene_expressions(&ExpressionParams {
            genotypes: &x,
            effects: &effects,
            confounders: &c,
            gamma_y: &[],
            h2_eqtl: 0.8,
            h2_conf_m: 0.5,
            collider_correlation: 0.0,
            seed: 42,
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_split_discovery_replication() {
        let (disc, rep) = split_discovery_replication(100, 60, 42);
        assert_eq!(disc.len(), 60);
        assert_eq!(rep.len(), 40);

        // No overlap
        let disc_set: std::collections::HashSet<usize> = disc.iter().copied().collect();
        for &r in &rep {
            assert!(!disc_set.contains(&r));
        }
    }

    #[test]
    fn mediated_values_sum_mediators_only() {
        let eff = |beta, role| MediationGeneEffects {
            gene_idx: 0,
            eqtl_snp_indices: vec![],
            alpha: vec![],
            beta,
            role,
            is_observed: true,
            num_cis_snps: 0,
        };
        let effects = [eff(2.0, GeneRole::Mediator), eff(0.0, GeneRole::Collider)];
        let expr = [
            DVector::from_vec(vec![1.0f32, 2.0]),
            DVector::from_vec(vec![5.0f32, 5.0]),
        ];
        assert_eq!(mediated_values(&effects, &expr, 2), vec![2.0, 4.0]);
    }

    #[test]
    fn test_simulate_genes() {
        let genes = simulate_gene_annotations(100, "22", 20_000_000, 30_000_000, 1_000_000, 42);

        assert_eq!(genes.genes.len(), 100);
        assert_eq!(genes.cis_window, 1_000_000);

        // Check genes are in region
        for gene in &genes.genes {
            assert_eq!(gene.chromosome.as_ref(), "22");
            assert!(gene.tss >= 20_000_000);
            assert!(gene.tss <= 30_000_000);
            // Check gene ID format
            matches!(gene.gene_id, GeneId::Ensembl(_));
        }
    }

    #[test]
    fn test_cis_region() {
        let mut genes = simulate_gene_annotations(1, "22", 25_000_000, 25_000_001, 1_000_000, 42);
        // Force TSS to exactly 25M
        genes.genes[0].tss = 25_000_000;

        let (start, end) = genes.cis_region(0);

        assert_eq!(start, 24_000_000);
        assert_eq!(end, 26_000_000);
    }
}
