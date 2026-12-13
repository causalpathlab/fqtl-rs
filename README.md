# fqtl-rs

**fqtl** — functions for QTL analysis.

- Crate / library: `fqtl-rs`
- CLI binary: `fqtl`

## Build

```bash
cargo build --release
cargo test
```

Optional GPU backends:

```bash
cargo build --release --features metal   # macOS
cargo build --release --features cuda    # Linux + CUDA
```

## Subcommands

### Simulation

- **`sim`** — one simulator built from shared parts: genotypes (admixed dosages in independent
  LD blocks, a Wright–Fisher simulation, or a PLINK BED with `--bed-prefix`), sparse causal
  effects on one or more traits (additive, dominant or recessive; `--num-genetic-factors` for
  correlated traits), dense polygenic effects, ancestry and low-rank confounders, noise
  (Gaussian, t3, skewed or variance QTLs), and SNP → expression → phenotype mediation
  (`--mediation`). Each term is scaled to its share of the phenotype variance on the sample.
  The sum is each trait's liability: `--trait-type continuous|binary|poisson|negbin` observes it
  as itself, as cases (`--prevalence`) or as counts (`--mean-count`, `--dispersion`). In the ground
  truth, `effect` is on the liability scale and `theta_cut1/2` (each cut's target contrast) on the
  observed trait's scale: a risk difference for a binary trait, a difference in mean count for counts.
  `--preset natto|susie|mediation` sets the defaults of each kind of benchmark, and any flag
  given overrides them (`fqtl sim --help` lists them).
  It writes the genotypes, `{out}.pheno.tsv.gz`, `{out}.covar.tsv.gz`,
  `{out}.ground_truth.tsv.gz` and the LD blocks; `--sumstat` adds GWAS summary statistics and
  LD scores, and `--mediation` the expression, gene and eQTL tables

### Covariates

- **`pcs`** — principal components written as a covariate table (`{out}.pcs.tsv.gz`:
  `iid PC1 .. PCk`): ancestry PCs of a BED over all its individuals (`--bed-prefix`, best an
  LD-pruned set; `fit-natto --pc-bed` instead computes them over the fit's individuals), or
  expression PCs of a phenotype table (`--pheno`). `--loco` writes one set per chromosome,
  each leaving that chromosome out (`{out}.loco-{chr}.pcs.tsv.gz`), so the variants being
  fine-mapped never enter their own PCs

`fit-natto` and `fit-susie` take several covariate tables, joined by individual id:
`--covar covar.tsv,anc.loco-{chr}.pcs.tsv.gz,expr.pcs.tsv.gz`. `{chr}` in a path stands for
`--chromosome` (as genotypes name it: `chr1` is `1`), which picks each chromosome's
leave-one-out PCs.

### Missing genotype calls

- **`impute`** — missing calls filled from LD, written as a PLINK BED (`{out}.bed/.bim/.fam`).
  In each LD block, a variant with missing calls is regressed (ridge) on its most correlated
  neighbours (`--num-neighbours`, default 20) over the individuals called at it.
  A missing call becomes the predicted dosage's nearest genotype when the prediction is within
  `--max-distance` (default 0.25) of it; otherwise it stays missing.
  Only informed calls are made: the neighbours must explain at least `--min-r2` (default 0.5)
  of the variant's variance, and the individual must be called at neighbours carrying at least
  half of the regression's weight.
- `fit-natto` and `fit-susie` take `--impute-missing none|ld`.
  `none` (the default) leaves missing calls to the fit: `fit-natto` leaves each out of its
  variant's fit, and `fit-susie` fills each with its variant's mean.
  `ld` first fills them as `impute` does, among the fit's own individuals and in the blocks it
  fits; the calls it cannot make go to the fit as missing.

### Fine-mapping and regression

- **`fit-natto`** — NATTO (Nuisance effect Accumulator to Test Treatment Outcome): causal selection of 0/1/2 variants (individual-level).
  Each cut's contrast is AIPW by default, with cross-fitted kernel-ridge expected outcomes on the
  confounders and the selected effects; `--estimator hajek` gives the Hájek contrast.
  A variant is selected while its joint Wald test of both cuts passes a Bonferroni cutoff
  at 5% over the block's variants. On 2000 null simulations (n = 2000, 40 variants,
  covariates driving the phenotype), the default gave a false credible set in 6.1% of
  them (95% CI 5.1–7.1%).
  The excess came from variants with about 25 homozygotes,
  whose `G >= 2` cut has its covariance estimated from few samples.
  `--estimator hajek` gave 4.75%.
  Raising `--min-arm-ess` from 20 to 30 gave 5.5%,
  but recall of a recessive effect at those variants fell from about 70% to under 10%
- **`fit-susie`** — SuSiE on individual-level genotypes and a phenotype, per LD block,
  as susieR: covariates and an intercept are regressed out of both the phenotype and the
  genotypes (the finemapping vignette's recipe), then `susie()` at its defaults (checked
  against susieR 0.14.2 in `tests/susier_reference.rs`).
  PIPs are susieR's (`susie_get_pip` with `prune_by_cs = FALSE`):
  every effect with a nonzero prior variance counts, credible set or not,
  so a PIP in the middle overstates the chance the variant is causal:
  in our simulations about 4% of variants with a PIP of 0.2–0.4 were causal.
  Call variants from the credible sets or a high PIP. The same holds for `fit-susie-rss`
- **`fit-susie-rss`** — SuSiE from GWAS z-scores and an LD reference panel
  (`--algorithm ibss|mcmc`, IBSS as susieR's `susie_rss`). `--ld-svd FILE` reads each block's LD
  eigen basis from `ld-svd` instead of computing it
- **`ld-svd`** — each LD block's eigen basis of the reference panel (`D`, `V` of the
  standardized genotypes, rank `--max-rank`), written once to `{out}.ld_svd.safetensors` for
  `fit-susie-rss --ld-svd`. Give it the reference and LD-block arguments the fits use; a fit
  refuses a file of other individuals, blocks or rank. Traits missing some of a block's
  z-scores still get an SVD of their own variants
- **`fit-regression`** — generic SGVB regression
  (`--likelihood gaussian|poisson|negbin` × `--model gaussian|susie`). The mean and the scale
  (log-variance or log-dispersion, on `--x-var`) each have a per-output intercept, a point
  estimate outside the coefficients' prior started at the fit with no features
  (`{out}.intercept.parquet`); a constant column of X or `--x-var` is refused

Flags mean the same thing in every command: `-L/--num-components`, `--num-iterations`,
`--jobs`, `-o/--output`; for IBSS (`fit-susie`, `fit-susie-rss`), `--tol`; for SGVB
(`fit-regression`), `--learning-rate`, `--num-mc-samples` and `--device`/`--device-id`.
See `docs/CONVENTIONS.md`.

I/O focuses on PLINK filesets, delimited/parquet matrices, interval BED, and GFF/GTF.
Single-cell count / pseudobulk paths are out of scope.

```bash
fqtl --help
```

Every command writes `{out}.parameters.json`: the command, fqtl's version, a `run_key`
naming what the run computes, every argument (defaults included) and a summary of the run.
A run claims its prefix by creating that file (empty until the run finishes), so it never
overwrites another run's outputs: a second run on the same `-o` stops at once.

The fine-mapping commands (`fit-natto`, `fit-susie`, `fit-susie-rss`) write their results as
parquet: `{out}.results.parquet` (one row per variant and trait: `chr pos snp_id trait
block pip cs posterior_mean posterior_se z_marginal`, plus method extras; `cs` is the
number of the effect whose credible set holds the variant, or null) and
`{out}.credible_sets.parquet` (one row per member). Each LD block is one row group, whose
statistics let a reader skip to a region, and `snp_id` and `trait` have bloom filters, so
lookups of a variant or a gene are fast, e.g. in DuckDB:

```sql
SELECT * FROM 'run.results.parquet' WHERE chr = '1' AND pos BETWEEN 1e6 AND 2e6 AND pip > 0.5;
SELECT * FROM 'run.credible_sets.parquet' WHERE trait = 'ENSG00000141510';
```

pandas, polars and R's arrow read them too. Chromosomes are named one way (`1`–`22`, `X`,
`Y`, `XY`, `MT`; no `chr` prefix), whatever the inputs used: PLINK's 23–26 read as
`X`, `Y`, `XY`, `MT`. Inputs (summary statistics, BED, phenotype
tables) and the simulators' outputs stay text.

### Splitting a run into shards

`fit-natto`, `fit-susie`, `fit-susie-rss` and `ld-svd` take `--shard I/N` (I from 1 to N), to split
one run into N jobs, e.g. on a cluster. Each shard fits a stretch of consecutive LD blocks
(the N stretches of about equal expected cost) and writes to `{output}.shard-I-of-N.*`.
`fqtl merge` joins them into the outputs the whole run would have written:

```bash
for i in 1 2 3 4; do fqtl fit-susie ... -o run --shard $i/4; done
fqtl merge -o run run.shard-{1,2,3,4}-of-4
```

Whatever the blocks share is still computed in every shard: estimated LD blocks (give
`--ld-blocks` to skip that) and `fit-natto --pc-bed` PCs.
`merge` refuses shards of different runs (another `run_key`: other arguments, inputs or
version), a shard given twice, or a missing one.

## Driving fqtl from an AI assistant (MCP)

`fqtl mcp` serves the commands above as [Model Context Protocol](https://modelcontextprotocol.io)
tools on stdin/stdout. Register it with a client, for example Claude Code:

```bash
claude mcp add fqtl -- fqtl mcp
```

| Tool | What it does |
|---|---|
| `commands` | the subcommands, or one command's flags (help, default, choices) |
| `run` | checks a command's flags with fqtl's own parser, then starts it as a background job; refuses if any `{output}.*` file exists. Positional arguments (`merge`'s shard prefixes) go by name, like flags |
| `job_status`, `job_wait`, `job_cancel` | a job's state and the end of its log; wait (up to 120 s per call); stop it |
| `results` | a finished run's parameters, credible sets with their top variants and PIPs, and the highest-PIP variants |

A job runs fqtl's own binary in its own process group, logs to `{output}.log`, and leaves
`{output}.cmd.sh` to replay it. Jobs end when the server ends.

### Cluster runs (Slurm)

Four more tools fan a command out as tasks: the shards of a fit plus the merge that joins
them, or a grid of commands (for example simulations over seeds). Tasks run as Slurm job
arrays, or as background processes on the server's machine (`executor: local`).

| Tool | What it does |
|---|---|
| `cluster_submit` | `command`, `flags`, then `shards: N` (N fit shards, then a merge into `output` once they all end) or `tasks: [{...}, ...]` (one task per object, its flags over `flags`); `executor: slurm\|local`; resources `threads`, `mem_gb`, `time_mins`, `partition`, `account`, `prologue` (shell lines before each task, e.g. `module load ...`), `max_running`. Every task is checked with fqtl's parser before anything is submitted |
| `cluster_status` | a run's tasks by state (done, failed, running, pending, ending, lost, cancelled), each failed task's exit and log tail, and the merge's state; with no run, every run. A Slurm task gone from the queue without a visible `exit.json` is `ending` for a few minutes after its last write (a shared file system can show the file late), then `lost` |
| `cluster_resubmit` | runs again every task that did not finish, keeping the earlier attempts, optionally with more time, memory or threads; refused while tasks are queued or running, or if their inputs changed |
| `cluster_cancel` | cancels a run's own job arrays, by id |

A run lives in `fqtl-runs/<name>/`, under the server's working folder: the tasks, a copy of the
binary they run (so a rebuild does not change a queued run), each task's log, and the
`exit.json` its wrapper writes however the task ends. Those files, not the queue, decide whether
a task finished, so a run outlives the server that submitted it. A task whose inputs changed
since the run was submitted does not run. Defaults for the resources can
go in `~/.config/fqtl/slurm.json`, with the same keys (e.g. `{"partition": "general",
"account": "mylab", "max_running": 50}`); a call's own values come first.

Run the server where `sbatch` works, usually a login node, with the cluster's paths. If that
node's C library is too old for a binary built elsewhere, build a static one:

```bash
rustup target add x86_64-unknown-linux-musl
CC_x86_64_unknown_linux_musl=gcc cargo build --release --target x86_64-unknown-linux-musl
# target/x86_64-unknown-linux-musl/release/fqtl runs on any x86-64 Linux
```

## License

MIT
