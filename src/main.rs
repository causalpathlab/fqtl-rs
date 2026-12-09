mod fit_natto;
mod fit_prs_susie;
mod fit_regression;
mod fit_sumstat_mcmc;
mod fit_sumstat_sgvb;
mod sim_geno;
mod sim_mediation;
mod sim_natto;
mod sim_sumstat;

use fit_natto::*;
use fit_prs_susie::*;
use fit_regression::*;
use fit_sumstat_mcmc::*;
use fit_sumstat_sgvb::*;
use sim_geno::*;
use sim_mediation::*;
use sim_natto::*;
use sim_sumstat::*;

use anyhow::Result;
use clap::{Parser, Subcommand};
use colored::Colorize;

const LOGO: &str = include_str!("../logo.txt");

fn colorize_logo_line(line: &str) -> String {
    line.replace('●', &"●".bright_yellow().to_string())
        .replace('╱', &"╱".truecolor(0, 100, 0).to_string())
        .replace('╲', &"╲".truecolor(0, 100, 0).to_string())
        .replace('(', &"(".truecolor(0, 100, 0).to_string())
        .replace(')', &")".truecolor(0, 100, 0).to_string())
        .replace('\\', &"\\".truecolor(0, 100, 0).to_string())
        .replace('/', &"/".truecolor(0, 100, 0).to_string())
        .replace('~', &"~".truecolor(101, 67, 33).to_string())
}

fn print_logo() {
    for line in LOGO.lines() {
        println!("  {}", colorize_logo_line(line));
    }
    println!("  {}", "fqtl".bold());
    println!("  {}", "functions for QTL analysis".dimmed());
    println!();
}

#[derive(Parser)]
#[command(name = "fqtl")]
#[command(about = "fqtl: functions for QTL analysis")]
struct Cli {
    #[arg(short = 'v', long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    commands: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Simulate genotype data via Wright-Fisher forward simulation → PLINK BED
    SimGeno(SimGenoArgs),
    /// Simulate multi-trait GWAS summary statistics with LD blocks and confounders
    SimSumstat(SimSumstatArgs),
    /// Simulate mediation analysis data: SNP → Expression → Phenotype with confounders
    SimMediation(SimMediationArgs),
    /// Simulate 0/1/2 dosages with ancestry confounding, LD and non-additive effects (for natto)
    SimNatto(SimNattoArgs),
    /// NATTO: Nuisance-Adjusted Treatment-To-Outcome causal selection of 0/1/2 variants
    Natto(NattoArgs),
    /// Fine-map causal variants from GWAS summary statistics using variational SuSiE
    FitSumstatSgvb(FitSumstatSgvbArgs),
    /// Fine-map causal variants from GWAS summary statistics using MCMC (ESS)
    FitSumstatMcmc(FitSumstatMcmcArgs),
    /// Ridge PRS from z-scores + SuSiE fine-mapping on predicted phenotypes
    FitPrsSusie(FitPrsSusieArgs),
    /// Generic SGVB regression (Gaussian/NB/Poisson likelihoods × mean-field/SuSiE variational)
    #[command(alias = "regression")]
    FitRegression(FitRegressionArgs),
}

fn main() -> Result<()> {
    // Show logo if help is requested
    if std::env::args().any(|arg| arg == "--help" || arg == "-h") {
        print_logo();
    }

    let cli = Cli::parse();

    let default_filter = if cli.verbose {
        fqtl_rs::matrix_util::common_io::VERBOSE_LOG_FILTER
    } else {
        fqtl_rs::matrix_util::common_io::QUIET_LOG_FILTER
    };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default_filter))
        .init();

    match &cli.commands {
        Commands::SimGeno(args) => {
            sim_geno(args)?;
        }
        Commands::SimSumstat(args) => {
            sim_sumstat(args)?;
        }
        Commands::SimMediation(args) => {
            sim_mediation(args)?;
        }
        Commands::SimNatto(args) => {
            sim_natto(args)?;
        }
        Commands::Natto(args) => {
            fit_natto(args)?;
        }
        Commands::FitSumstatSgvb(args) => {
            fit_sumstat_sgvb(args)?;
        }
        Commands::FitSumstatMcmc(args) => {
            fit_sumstat_mcmc(args)?;
        }
        Commands::FitPrsSusie(args) => {
            fit_prs_susie(args)?;
        }
        Commands::FitRegression(args) => {
            fit_regression(args)?;
        }
    }

    Ok(())
}
