mod cli;

use cli::fit_natto::FitNattoArgs;
use cli::fit_regression::FitRegressionArgs;
use cli::fit_susie::FitSusieArgs;
use cli::fit_susie_rss::FitSusieRssArgs;
use cli::sim_geno::*;
use cli::sim_mediation::*;
use cli::sim_natto::*;
use cli::sim_sumstat::*;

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
    #[arg(short = 'v', long, global = true, help = "Log progress (info level)")]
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
    FitNatto(FitNattoArgs),
    /// SuSiE fine-mapping on individual-level genotypes and a phenotype (CAVI or SGVB)
    FitSusie(FitSusieArgs),
    /// SuSiE fine-mapping from GWAS summary statistics and an LD reference (SGVB, MCMC, or --prs)
    FitSusieRss(FitSusieRssArgs),
    /// Generic SGVB regression (Gaussian/NB/Poisson likelihoods × mean-field/SuSiE variational)
    FitRegression(FitRegressionArgs),
}

fn main() -> Result<()> {
    // Show logo if help is requested
    if std::env::args().any(|arg| arg == "--help" || arg == "-h") {
        print_logo();
    }

    let cli = Cli::parse();

    let default_filter = if cli.verbose {
        fqtl_rs::io::text::VERBOSE_LOG_FILTER
    } else {
        fqtl_rs::io::text::QUIET_LOG_FILTER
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
        Commands::FitNatto(args) => cli::fit_natto::run(args)?,
        Commands::FitSusie(args) => cli::fit_susie::run(args)?,
        Commands::FitSusieRss(args) => cli::fit_susie_rss::run(args)?,
        Commands::FitRegression(args) => cli::fit_regression::run(args)?,
    }

    Ok(())
}
