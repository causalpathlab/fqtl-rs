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
  effects on one or more traits (additive, dominant, recessive or heterozygous; `--num-genetic-factors` for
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
  `{out}.ground_truth.tsv.gz` and the LD blocks; `--write-sumstat` adds GWAS summary statistics and
  LD scores, and `--mediation` the expression, gene and eQTL tables

### Covariates

- **`pca`**: principal components written as a covariate table (`{out}.pcs.tsv.gz`:
  `iid PC1 .. PCk`): ancestry PCs of a BED over all its individuals (`--bed-prefix`, best an
  LD-pruned set; `fit-natto` and `fit-mtnatto` can instead compute them over the fit's individuals, with `--pc-bed`), or
  expression PCs of a phenotype table (`--pheno`). `--loco` writes one set per chromosome,
  each leaving that chromosome out (`{out}.loco-{chr}.pcs.tsv.gz`), so neither the variants
  being fine-mapped nor the gene they are tested on enter the PCs. For expression PCs it takes
  each gene's chromosome from `--genes`; a column that matches no gene enters no PC.
  PCs of other genes carry an environment the genes share. One that moves a single gene
  stays, and a variant with effects on many genes of other chromosomes can enter them

`fit-natto`, `fit-mtnatto`, `fit-susie` and `fit-mtsusie` take several covariate tables, joined by individual id:
`--covar covar.tsv,anc.loco-{chr}.pcs.tsv.gz,expr.loco-{chr}.pcs.tsv.gz`. `{chr}` in a path stands for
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
- `fit-natto`, `fit-mtnatto`, `fit-susie` and `fit-mtsusie` take `--impute-missing none|ld`.
  `none` (the default) leaves missing calls to the fit: the NATTO fits leave each out of its
  variant's fit, and `fit-susie` and `fit-mtsusie` fill each with its variant's mean.
  `ld` first fills them as `impute` does, among the fit's own individuals and in the blocks it
  fits; the calls it cannot make go to the fit as missing. Its settings there have the prefix
  `--impute-` (`--impute-min-r2`)

### Fine-mapping and regression

- **`fit-natto`** — NATTO (Nuisance effect Accumulator to Test Treatment Outcome): causal selection of 0/1/2 variants (individual-level).
  Each cut's contrast weighs the samples by overlap (the exposed by one minus their propensity, the
  others by it) and adjusts for cross-fitted kernel-ridge expected outcomes on the confounders and the
  selected effects; `--estimator hajek` takes a constant expected outcome instead.
  Each round selects one effect by the variants' Bayes factors, of both cuts jointly, while its
  credible set holds a variant whose joint Wald test of both cuts passes a Bonferroni cutoff
  at 5% over the block's variants. The selected variant's genotype then joins the covariates
  of every variant, and each effect is selected again given the others until none changes.
  Each cut's variance has a small-sample correction and
  is referred to Student's t on its Welch degrees of freedom, so the test holds with few
  carriers or homozygotes. On 2000 null simulations (n = 2000, 40 variants, ancestry
  driving the phenotype), the default gave a false credible set in 5.6% of them
  (95% CI 4.6–6.6%), and at n = 200 with 1000 variants in 5.7% of 1000 (4.3–7.1%).
  `{out}.effects.parquet` describes each selected effect: the weight of each way to split the
  genotypes (0 against 1 and 2 copies, 0 and 1 against 2, 1 against 0 and 2) and the heaviest
  (`mode`: `0|12`, `01|2` or `1|02`), and how the trait differs between none, one
  and two copies.
  `--pip nested` computes the PIPs another way: a variant's Bayes factor is how much the trait
  improves its propensity, averaged over four modes of action, the three splits and an additive
  one; in `fit-mtnatto` an effect has one mode on all its traits. The effects table then weighs the
  four modes. Each effect is estimated and tested as with the default
  (`--pip asymptotic-normality`), but which variants are selected, and in what order, can differ
- **`fit-mtnatto`**: multi-trait NATTO: all the traits of `--pheno` are fitted together, with
  `fit-natto`'s settings; one trait gives `fit-natto`'s results. Each effect is on one variant and
  acts on a subset of the traits, or is absent (prior probability 1/2 for each trait, and for
  absence). The traits share each variant's propensities and the selected variants' genotypes;
  each has its own expected outcome, and is used as given. A round tests a variant on all the
  traits at once, with a Bonferroni cutoff at 5% over the run's variants.
  `pip`, `pip_any` and `cs` are as in `fit-mtsusie`, and the effects table has every effect on every
  trait, with the probability that it acts there (`trait_prob`). The traits are taken as
  independent given the covariates, and many traits that share an unmeasured environment pass the
  test together by chance. The run logs the correlation that the covariates leave between traits,
  and warns when it could more than double the rate of false effects. Expression PCs of other
  genes (`pca --pheno --loco`, as `--covar`) carry such an environment
- **`fit-susie`** — SuSiE on individual-level genotypes and a phenotype, per LD block,
  as susieR: covariates and an intercept are regressed out of both the phenotype and the
  genotypes (the finemapping vignette's recipe), then `susie()` at its defaults (checked
  against susieR 0.14.2 in `tests/susier_reference.rs`).
  PIPs are susieR's (`susie_get_pip` with `prune_by_cs = FALSE`):
  every effect with a nonzero prior variance counts, credible set or not,
  so a PIP in the middle overstates the chance the variant is causal. The same holds for
  `fit-susie-rss`
- **`fit-mtsusie`**: multi-trait SuSiE on individual-level genotypes: all the traits of
  `--pheno` (one gene over several tissues or cell types, say) are fitted together in each LD
  block, after `fit-susie`'s covariate recipe. Each effect is on one variant and acts on a
  subset of the traits, or is absent (prior probability 1/2 for each trait, and for absence).
  `pip` is the probability that the variant acts on that trait, `pip_any` on some trait, and a
  `cs` number names the same effect on every trait it acts on. Each trait may miss its own
  individuals. The traits are taken as independent given the covariates: an environment they
  share, left out of `--covar`, gives false credible sets. The run logs the correlation the
  covariates leave between traits (`trait_correlation` in the parameters file), and warns when
  it is above 0.2, or above 0.5 for one pair of traits; shared genetic effects raise it too
- **`switch`**: after a single-trait and a multi-trait fit of one method (`fit-susie` and
  `fit-mtsusie`, or `fit-natto` and `fit-mtnatto`) on the same data, each trait's result in each
  LD block from one of the two; neither fit changes. Two traits share a causal variant when their
  single-trait credible sets say so: one shared variant is likelier than two distinct ones
  (coloc's H4 against H3, as a Bayes factor above 1). A trait with a shared set takes the
  multi-trait result, and one whose sets are all its own the single-trait result. A trait with no
  set takes the multi-trait result only if other traits in the block share. The tables are the
  fits' own with a `fit` column (`single` or `multi`), and `{out}.shared_sets.parquet` has the log
  Bayes factor of every two sets with a variant in common. A trait takes one result for the whole
  block, and a variant whose name its LD block repeats (`.`, say) counts as in common with none:
  `fqtl switch --single-trait one --multi-trait all -o switched`
- **`fit-susie-rss`** — SuSiE from GWAS z-scores and an LD reference panel
  (`--algorithm ibss|mcmc`, IBSS as susieR's `susie_rss`). `--ld-svd FILE` reads each block's LD
  eigen basis from `ld-svd` instead of computing it
- **`ld-svd`** — each LD block's eigen basis of the reference panel (`D`, `V` of the
  standardized genotypes, rank `--ld-svd-rank`), written once to `{out}.ld_svd.safetensors` for
  `fit-susie-rss --ld-svd`. Give it the reference and LD-block arguments the fits use; a fit
  refuses a file of other individuals, blocks or rank. Traits missing some of a block's
  z-scores still get an SVD of their own variants
- **`fit-regression`** — generic SGVB regression
  (`--likelihood gaussian|poisson|negbin` × `--model gaussian|susie`). The mean and the scale
  (log-variance or log-dispersion, on `--x-var`) each have a per-output intercept, a point
  estimate outside the coefficients' prior started at the fit with no features
  (`{out}.intercept.parquet`); a constant column of X or `--x-var` is refused

Flags mean the same thing in every command: `-L/--num-components`, `--num-iterations`,
`--threads`, `-o/--output`; for IBSS (`fit-susie`, `fit-mtsusie`, `fit-susie-rss`), `--tol`; for SGVB
(`fit-regression`), `--learning-rate`, `--num-mc-samples` and `--device`/`--device-id`.
See `docs/CONVENTIONS.md`.

I/O focuses on PLINK filesets, delimited/parquet matrices, interval BED, and GFF/GTF.
Single-cell count / pseudobulk paths are out of scope.

```bash
fqtl --help
```

Every command writes `{out}.parameters.json`: the command, fqtl's version, a `run_key`
naming what the run computes, every argument (defaults included) and a summary of the run.
A run claims its prefix by creating that file (empty until the run finishes), and stops at
once if another run has it, or if a file it would write is there already: nothing is ever
overwritten. A run that fails removes what it wrote; one that was killed leaves its files,
which the next run on the same `-o` replaces.

The fine-mapping commands (`fit-natto`, `fit-mtnatto`, `fit-susie`, `fit-mtsusie`, `fit-susie-rss`) write their results as
parquet: `{out}.results.parquet` (one row per variant and trait: `chr pos snp_id trait
block pip cs posterior_mean posterior_se z_marginal`, plus method extras; `cs` is the
number of the effect whose credible set holds the variant, or null) and
`{out}.credible_sets.parquet` (one row per member). Each LD block is one row group, whose
statistics let a reader skip to a region, and `snp_id` and `trait` have bloom filters, so
lookups of a variant or a gene are fast, e.g. in DuckDB:

```sql
SELECT * FROM 'run.results.parquet' WHERE chr = '1' AND pos BETWEEN 1e6 AND 2e6 AND pip > 0.5;
SELECT * FROM 'run.credible_sets.parquet' WHERE trait = 'GENE1';
```

pandas, polars and R's arrow read them too. Chromosomes are named one way (`1`–`22`, `X`,
`Y`, `XY`, `MT`; no `chr` prefix), whatever the inputs used: PLINK's 23–26 read as
`X`, `Y`, `XY`, `MT`. Inputs (summary statistics, BED, phenotype
tables) and the simulators' outputs stay text.

### Splitting a run into shards

`fit-natto`, `fit-mtnatto`, `fit-susie`, `fit-mtsusie`, `fit-susie-rss` and `ld-svd` take `--shard I/N` (I from 1 to N), to split
one run into N jobs, e.g. on a cluster. Each shard fits a stretch of consecutive LD blocks
(the N stretches of about equal expected cost) and writes to `{output}.shard-I-of-N.*`.
`fqtl merge` joins them into the outputs the whole run would have written:

```bash
for i in 1 2 3 4; do fqtl fit-susie ... -o run --shard $i/4; done
fqtl merge -o run run.shard-{1,2,3,4}-of-4
```

Whatever the blocks share is still computed in every shard: estimated LD blocks (give
`--ld-blocks` to skip that) and the NATTO fits' `--pc-bed` PCs.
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
| `job_start` | checks a command's flags with fqtl's own parser, then starts it as a background job; refuses if any `{output}.*` file exists. Positional arguments (`merge`'s shard prefixes) go by name, like flags |
| `job_status`, `job_wait`, `job_cancel` | a job's state and the end of its log; wait (up to 120 s per call); stop it |
| `results` | a finished run's parameters, credible sets with their top variants and PIPs, and the highest-PIP variants |

A job runs fqtl's own binary in its own process group, logs to `{output}.log`, and leaves
`{output}.cmd.sh` to replay it. Jobs end when the server ends.

### Batch runs (Slurm or local)

Four more tools fan a command out as tasks: the shards of a fit plus the merge that joins
them, or a grid of commands (for example simulations over seeds). Tasks run as Slurm job
arrays, or as background processes on the server's machine (`executor: local`).

| Tool | What it does |
|---|---|
| `batch_submit` | `command`, `flags`, then `shards: N` (N fit shards, then a merge into `output` once they all end) or `tasks: [{...}, ...]` (one task per object, its flags over `flags`); `executor: slurm\|local`; resources `threads`, `mem_gb`, `time_mins`, `partition`, `account`, `prologue` (shell lines before each task, e.g. `module load ...`), `max_running`. Every task is checked with fqtl's parser before anything is submitted |
| `batch_status` | a run's tasks by state (done, failed, running, pending, ending, lost, cancelled), each failed or lost task's exit and log tails (Slurm's own log too, which tells of a memory limit), and the merge's state; with no run, every run. A Slurm task found gone from the queue without a visible `exit.json` is `ending` for two minutes (a shared file system can show the file late), then `lost` |
| `batch_resubmit` | runs again every task that did not finish, keeping the earlier attempts, optionally with more time, memory or threads; refused while tasks are queued or running, or if their inputs changed |
| `batch_cancel` | cancels a run's own job arrays, by id |

A run lives in `fqtl-runs/<name>/`, under the server's working folder: the tasks, a copy of the
binary they run (so a rebuild does not change a queued run), each task's log, and the
`exit.json` its wrapper writes however the task ends. Those files, not the queue, decide whether
a task finished, so a run outlives the server that submitted it. A task that Slurm stops and
queues again runs again. A task whose inputs changed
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
