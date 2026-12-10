use super::common::at_least;
use anyhow::Result;
use clap::Args;
use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::plink::write_plink;
use fqtl_rs::io::text::{mkdir_parent, open_buf_writer};
use fqtl_rs::simulation::dosage_confounded::{
    simulate_dosage_confounded, DosageSimParams, EffectMode, NoiseModel,
};
use log::info;
use serde::Serialize;
use std::io::Write;

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct SimNattoArgs {
    #[arg(
        short,
        long,
        help = "Output prefix: {out}.bed/.bim/.fam, .pheno.tsv, .covar.tsv, .truth.tsv"
    )]
    pub output: Box<str>,

    #[arg(long, value_parser = at_least(1), default_value = "2000", help = "Number of individuals")]
    pub num_individuals: usize,

    #[arg(long, value_parser = at_least(1), default_value = "40", help = "Number of variants")]
    pub num_snps: usize,

    #[arg(long, value_parser = at_least(1), default_value = "10", help = "Variants per LD block")]
    pub block_size: usize,

    #[arg(
        long,
        default_value = "0.7",
        help = "AR(1) correlation of the haplotype latent within a block"
    )]
    pub ld_rho: f64,

    #[arg(long, default_value = "3", help = "Number of ancestral populations")]
    pub num_pops: usize,

    #[arg(
        long,
        default_value = "0.15",
        help = "Balding–Nichols Fst (0 = ancestry does not act on genotypes)"
    )]
    pub fst: f64,

    #[arg(
        long,
        default_value = "0.5",
        help = "Dirichlet concentration of admixture"
    )]
    pub admix_alpha: f64,

    #[arg(
        long,
        default_value = "0.1",
        help = "Minimum ancestral allele frequency"
    )]
    pub maf_min: f64,

    #[arg(
        long,
        default_value = "0.5",
        help = "Maximum ancestral allele frequency"
    )]
    pub maf_max: f64,

    #[arg(
        long,
        default_value = "3",
        help = "Causal variants (one per block, from the first block)"
    )]
    pub num_causal: usize,

    #[arg(
        long,
        default_value = "0.2",
        help = "Outcome variance explained by causal variants"
    )]
    pub h2: f64,

    #[arg(
        long,
        default_value = "0.2",
        help = "Outcome variance explained by ancestry directly (0 = no ancestry → outcome)"
    )]
    pub pve_conf: f64,

    #[arg(
        long,
        value_delimiter = ',',
        default_value = "additive,dominant,recessive",
        help = "Effect modes cycled over causal variants (additive|dominant|recessive)"
    )]
    pub modes: Vec<String>,

    #[arg(
        long,
        default_value = "0",
        help = "Extra covariates that affect nothing"
    )]
    pub num_noise_covar: usize,

    #[arg(
        long,
        default_value = "0",
        help = "Unlinked genome-wide variants for ancestry PCs, written to {out}.bg.bed"
    )]
    pub num_background_snps: usize,

    #[arg(
        long,
        default_value = "gaussian",
        help = "Outcome noise: gaussian, t3 (heavy tails), skewed (centered chi-square 1), vqtl (null variants scale the noise sd)"
    )]
    #[serde(serialize_with = "noise_name")]
    pub noise: NoiseModel,

    #[arg(
        long,
        default_value = "3",
        help = "Variance-QTL variants for --noise vqtl"
    )]
    pub num_vqtl: usize,

    #[arg(
        long,
        default_value = "0.4",
        help = "Log-sd change per allele of each variance QTL"
    )]
    pub vqtl_effect: f64,

    #[arg(long, default_value = "1", help = "Chromosome label")]
    pub chromosome: Box<str>,

    #[arg(long, default_value = "42", help = "Random seed")]
    pub seed: u64,
}

/// `--noise` as spelled on the command line.
fn noise_name<S: serde::Serializer>(noise: &NoiseModel, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(noise.name())
}

/// Simulate and write the outputs; returns the run summary for the parameters file.
pub fn sim_natto(args: &SimNattoArgs) -> Result<serde_json::Value> {
    mkdir_parent(&args.output)?;
    let modes = args
        .modes
        .iter()
        .map(|m| m.parse())
        .collect::<Result<Vec<EffectMode>>>()?;
    let params = DosageSimParams {
        num_individuals: args.num_individuals,
        num_snps: args.num_snps,
        block_size: args.block_size,
        ld_rho: args.ld_rho,
        num_pops: args.num_pops,
        fst: args.fst,
        admix_alpha: args.admix_alpha,
        maf_min: args.maf_min,
        maf_max: args.maf_max,
        num_causal: args.num_causal,
        h2: args.h2,
        pve_conf: args.pve_conf,
        modes,
        num_noise_covar: args.num_noise_covar,
        num_background_snps: args.num_background_snps,
        noise: args.noise,
        num_vqtl: args.num_vqtl,
        vqtl_effect: args.vqtl_effect,
        chromosome: args.chromosome.clone(),
        seed: args.seed,
        ..DosageSimParams::default()
    };
    let sim = simulate_dosage_confounded(&params)?;
    let geno = &sim.geno;
    let out = &args.output;

    write_plink(out, geno)?;
    if sim.background.ncols() > 0 {
        let m = sim.background.ncols();
        let bg = GenotypeMatrix {
            genotypes: sim.background.map(|x| x as f32),
            individual_ids: geno.individual_ids.clone(),
            snp_ids: (0..m).map(|b| format!("bg{}", b + 1).into()).collect(),
            chromosomes: vec!["2".into(); m],
            positions: (1..=m as u64).map(|b| b * 100_000).collect(),
            allele1: vec!["A".into(); m],
            allele2: vec!["G".into(); m],
        };
        write_plink(&format!("{out}.bg"), &bg)?;
    }

    let mut w = open_buf_writer(&format!("{out}.pheno.tsv"))?;
    writeln!(w, "id\ty")?;
    for (id, y) in geno.individual_ids.iter().zip(&sim.y) {
        writeln!(w, "{id}\t{y:.6}")?;
    }
    w.flush()?;

    let mut w = open_buf_writer(&format!("{out}.covar.tsv"))?;
    write!(w, "id")?;
    for name in &sim.covar_names {
        write!(w, "\t{name}")?;
    }
    writeln!(w)?;
    for (i, id) in geno.individual_ids.iter().enumerate() {
        write!(w, "{id}")?;
        for c in 0..sim.covar.ncols() {
            write!(w, "\t{:.6}", sim.covar[(i, c)])?;
        }
        writeln!(w)?;
    }
    w.flush()?;

    let mut w = open_buf_writer(&format!("{out}.truth.tsv"))?;
    writeln!(w, "snp_id\tcausal\tmode\tbeta\ttheta_cut1\ttheta_cut2")?;
    for (j, snp) in geno.snp_ids.iter().enumerate() {
        match sim.causal.iter().position(|&c| c == j) {
            Some(c) => writeln!(
                w,
                "{snp}\t1\t{}\t{:.6}\t{:.6}\t{:.6}",
                sim.modes[c].name(),
                sim.beta[c],
                sim.theta_cut[c][0],
                sim.theta_cut[c][1]
            )?,
            None if sim.vqtl.contains(&j) => writeln!(w, "{snp}\t0\tvqtl\t0\t0\t0")?,
            None => writeln!(w, "{snp}\t0\tnone\t0\t0\t0")?,
        }
    }
    w.flush()?;

    let causal: Vec<&str> = sim
        .causal
        .iter()
        .map(|&j| geno.snp_ids[j].as_ref())
        .collect();
    info!(
        "sim-natto: {} individuals × {} variants, causal {:?}; wrote {out}.*",
        geno.num_individuals(),
        geno.num_snps(),
        causal
    );
    Ok(serde_json::json!({
        "num_individuals": geno.num_individuals(),
        "num_snps": geno.num_snps(),
        "causal": causal,
    }))
}
