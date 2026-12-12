mod cli;
mod cluster;
mod mcp;

use cli::fit_natto::FitNattoArgs;
use cli::fit_regression::FitRegressionArgs;
use cli::fit_susie::FitSusieArgs;
use cli::fit_susie_rss::FitSusieRssArgs;
use cli::impute::ImputeArgs;
use cli::ld_svd::LdSvdArgs;
use cli::merge::MergeArgs;
use cli::pcs::PcsArgs;
use cli::sim_geno::*;
use cli::sim_mediation::*;
use cli::sim_natto::*;
use cli::sim_sumstat::*;

use anyhow::Result;
use clap::{Parser, Subcommand};
use colored::Colorize;
use fqtl_rs::io::results;
use log::info;
use serde::Serialize;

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

/// Serialized as `{"command": <subcommand name>, "args": {...}}`; serde's
/// kebab-case variant names are clap's subcommand names.
#[derive(Subcommand, Serialize)]
#[serde(tag = "command", content = "args", rename_all = "kebab-case")]
enum Commands {
    /// Simulate genotype data via Wright-Fisher forward simulation → PLINK BED
    SimGeno(SimGenoArgs),
    /// Simulate multi-trait GWAS summary statistics with LD blocks and confounders
    SimSumstat(SimSumstatArgs),
    /// Simulate mediation analysis data: SNP → Expression → Phenotype with confounders
    SimMediation(SimMediationArgs),
    /// Simulate 0/1/2 dosages with ancestry confounding, LD and non-additive effects (for natto)
    SimNatto(SimNattoArgs),
    /// Principal components as a covariate table: ancestry PCs of a BED (--loco: per chromosome) or expression PCs
    Pcs(PcsArgs),
    /// Each LD block's eigen basis of a reference panel, cached for fit-susie-rss --ld-svd
    LdSvd(LdSvdArgs),
    /// Missing genotype calls filled from LD, block by block, written as a PLINK BED
    Impute(ImputeArgs),
    /// NATTO (Nuisance effect Accumulator to Test Treatment Outcome): causal selection of 0/1/2 variants
    FitNatto(FitNattoArgs),
    /// SuSiE fine-mapping on individual-level genotypes and a phenotype (IBSS)
    FitSusie(FitSusieArgs),
    /// SuSiE fine-mapping from GWAS summary statistics and an LD reference (IBSS, MCMC, or --prs)
    FitSusieRss(FitSusieRssArgs),
    /// Generic SGVB regression (Gaussian/NB/Poisson likelihoods × mean-field/SuSiE variational)
    FitRegression(FitRegressionArgs),
    /// Join the shards of a fit or ld-svd run with --shard I/N into the outputs of the whole run
    Merge(MergeArgs),
    /// Serve these commands to an AI assistant as MCP tools (JSON-RPC on stdin/stdout)
    Mcp(McpArgs),
    /// Run one task of a cluster run, or all of them on this machine (used by the runs themselves)
    #[command(hide = true)]
    Task(cluster::task::TaskArgs),
}

/// `fqtl mcp` takes no flags: register it with an MCP client, e.g.
/// `claude mcp add fqtl -- fqtl mcp`.
#[derive(clap::Args, Serialize)]
struct McpArgs {}

impl Commands {
    /// The output prefix: `{out}.parameters.json` and the command's files
    /// (a shard's own, `{out}.shard-I-of-N`); none for `mcp`, which writes no
    /// files.
    fn output(&self) -> Option<String> {
        Some(match self {
            Commands::SimGeno(a) => a.output.to_string(),
            Commands::SimSumstat(a) => a.output.to_string(),
            Commands::SimMediation(a) => a.output.to_string(),
            Commands::SimNatto(a) => a.output.to_string(),
            Commands::Pcs(a) => a.run.output.to_string(),
            Commands::LdSvd(a) => a.shard.output(&a.run.output),
            Commands::Impute(a) => a.run.output.to_string(),
            Commands::FitNatto(a) => a.shard.output(&a.run.output),
            Commands::FitSusie(a) => a.shard.output(&a.run.output),
            Commands::FitSusieRss(a) => a.shard.output(&a.run.output),
            Commands::FitRegression(a) => a.run.output.to_string(),
            Commands::Merge(a) => a.output.to_string(),
            Commands::Mcp(_) | Commands::Task(_) => return None,
        })
    }

    /// Run the command; returns its summary for the parameters file.
    fn run(&self) -> Result<serde_json::Value> {
        match self {
            Commands::SimGeno(a) => sim_geno(a),
            Commands::SimSumstat(a) => sim_sumstat(a),
            Commands::SimMediation(a) => sim_mediation(a),
            Commands::SimNatto(a) => sim_natto(a),
            Commands::Pcs(a) => cli::pcs::run(a),
            Commands::LdSvd(a) => cli::ld_svd::run(a),
            Commands::Impute(a) => cli::impute::run(a),
            Commands::FitNatto(a) => cli::fit_natto::run(a),
            Commands::FitSusie(a) => cli::fit_susie::run(a),
            Commands::FitSusieRss(a) => cli::fit_susie_rss::run(a),
            Commands::FitRegression(a) => cli::fit_regression::run(a),
            Commands::Merge(a) => cli::merge::run(a),
            Commands::Mcp(_) => mcp::serve().map(|()| serde_json::Value::Null),
            Commands::Task(a) => cluster::task::run(a).map(|()| serde_json::Value::Null),
        }
    }

    /// The command's name and its arguments, as the parameters file records them.
    fn name_and_args(&self) -> Result<(String, serde_json::Value)> {
        let mut tagged = serde_json::to_value(self)?;
        let name = tagged["command"].as_str().unwrap_or_default().to_owned();
        Ok((name, tagged["args"].take()))
    }

    /// What the run computes, from its inputs as they are now.
    fn run_key(&self) -> Result<String> {
        let (name, args) = self.name_and_args()?;
        Ok(results::compute_run_key(&name, &args))
    }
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

    let command = &cli.commands;
    // serialized first: a failure here must not come after a long run
    let (name, args) = command.name_and_args()?;

    let started = std::time::Instant::now();
    info!("fqtl {name} {}: started", env!("CARGO_PKG_VERSION"));
    let Some(out) = command.output() else {
        command.run()?;
        return Ok(());
    };
    // what the run computes, from its inputs as they are when it starts;
    // a merge writes the merged run's parameters, with the shards' key
    let run_key = match command {
        Commands::Merge(_) => None,
        _ => Some(results::compute_run_key(&name, &args)),
    };
    // held until the parameters are written
    let claim = cli::claim::claim_output(&out)?;
    let summary = match command.run() {
        Ok(summary) => summary,
        Err(e) => {
            claim.release();
            return Err(e);
        }
    };
    match run_key {
        Some(key) => results::write_parameters(&out, &name, &key, args, summary)?,
        None => results::write_parameters_json(&out, &summary)?,
    }
    info!(
        "fqtl {name}: finished in {:.1}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
