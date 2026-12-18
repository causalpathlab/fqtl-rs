# fqtl

Functions for QTL analysis: fine-mapping of causal variants, one trait or many at a time,
from genotypes or GWAS summary statistics, with simulators to test it on.

Two families of methods share their inputs, flags and output format:

- **SuSiE**, checked against susieR, for individual-level data and for summary statistics.
- **NATTO** (Nuisance effect Accumulator to Test Treatment Outcome), which contrasts
  individuals with 0, 1 and 2 copies of a variant, adjusted for confounders,
  and so also finds dominant, recessive and heterozygous effects.

## Install

```bash
cargo install fqtl-rs    # installs the `fqtl` command
```

From a clone of this repository, `cargo build --release` writes `target/release/fqtl`.
`fit-regression` can run on a GPU: add `--features cuda` (Linux) or `--features metal` (macOS).
For a cluster whose C library is too old, see the
[static build](docs/MCP.md#batch-runs-slurm-or-local).

## Quick start

Simulate ten traits that share causal variants, fine-map them one at a time and together,
then take each trait's result from the fit that suits it:

```bash
fqtl sim --preset susie -o sim

fqtl fit-susie --bed-prefix sim --chromosome 1 --ld-blocks sim.ld_blocks.bed.gz \
  --pheno sim.pheno.tsv.gz --covar sim.covar.tsv.gz -o single

fqtl fit-mtsusie --bed-prefix sim --chromosome 1 --ld-blocks sim.ld_blocks.bed.gz \
  --pheno sim.pheno.tsv.gz --covar sim.covar.tsv.gz -o multi

fqtl switch --single-trait single --multi-trait multi -o switched
```

The true causal variants are in `sim.ground_truth.tsv.gz`. For NATTO, use `fit-natto` and
`fit-mtnatto` with the same arguments.

## Commands

| Command | What it does |
|---|---|
| **Fine-mapping** | |
| [`fit-susie`](docs/COMMANDS.md#fit-susie) | SuSiE on genotypes and a phenotype |
| [`fit-mtsusie`](docs/COMMANDS.md#fit-mtsusie) | SuSiE on several traits together |
| [`fit-susie-rss`](docs/COMMANDS.md#fit-susie-rss) | SuSiE on GWAS z-scores and an LD reference panel |
| [`fit-natto`](docs/COMMANDS.md#fit-natto) | NATTO on genotypes and a phenotype |
| [`fit-mtnatto`](docs/COMMANDS.md#fit-mtnatto) | NATTO on several traits together |
| [`switch`](docs/COMMANDS.md#switch) | each trait's single-trait or multi-trait result, by whether its credible sets are shared |
| **Preparing inputs** | |
| [`pca`](docs/COMMANDS.md#pca) | ancestry or expression PCs, as a covariate table |
| [`impute`](docs/COMMANDS.md#impute) | missing genotype calls filled from LD |
| [`ld-svd`](docs/COMMANDS.md#ld-svd) | the LD of a reference panel, computed once for many `fit-susie-rss` runs |
| **Other** | |
| [`sim`](docs/COMMANDS.md#sim) | simulated genotypes, traits and their ground truth |
| [`fit-regression`](docs/COMMANDS.md#fit-regression) | Bayesian regression for Gaussian, Poisson and negative binomial outcomes |
| [`merge`](docs/COMMANDS.md#splitting-a-run-into-shards) | joins the shards of a run split with `--shard I/N` |
| [`mcp`](docs/MCP.md) | serves these commands to an AI assistant |

`fqtl <command> --help` lists a command's flags and their defaults.

## Inputs and outputs

Genotypes are PLINK filesets (`.bed/.bim/.fam`). Phenotypes and covariates are tables with one
row per individual, and LD blocks and gene annotations are BED or GFF/GTF files.
Single-cell counts and pseudobulk are out of scope.

A fine-mapping run with `-o run` writes parquet tables, which DuckDB, pandas, polars and R's
arrow read:

| File | Contents |
|---|---|
| `run.results.parquet` | a row for each variant and trait: PIP, credible set, posterior mean and se |
| `run.credible_sets.parquet` | a row for each member of each credible set |
| `run.parameters.json` | the command, version, every argument and a summary of the run |

For example, in DuckDB:

```sql
SELECT * FROM 'run.results.parquet' WHERE chr = '1' AND pos BETWEEN 1e6 AND 2e6 AND pip > 0.5;
SELECT * FROM 'run.credible_sets.parquet' WHERE trait = 'GENE1';
```

A run never overwrites a file: it stops if its outputs are there already.

## Large runs

Split a run into jobs with `--shard`, then join them:

```bash
for i in 1 2 3 4; do fqtl fit-susie ... -o run --shard $i/4; done
fqtl merge -o run run.shard-{1,2,3,4}-of-4
```

`fqtl mcp` lets an AI assistant run fqtl, on this machine or as Slurm job arrays.
For Claude Code: `claude mcp add fqtl -- fqtl mcp`.

## Documentation

- [Commands](docs/COMMANDS.md): what each command does, the method behind it, and its output files
- [AI assistants and Slurm](docs/MCP.md): the MCP tools and batch runs
- [Conventions](docs/CONVENTIONS.md): the output columns, and the rules the code follows

## License

[MIT](LICENSE)
