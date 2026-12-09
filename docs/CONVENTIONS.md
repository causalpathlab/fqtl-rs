# Conventions

Rules for names, files and outputs in `fqtl-rs`. The 0.2 refactor brings the
existing code in line with them; new code follows them from the start.

## Library layout

- Fine-mapping methods are peers at the top level: `natto`, `susie`,
  `regression`. The inference engines they run on live under `engine`
  (`engine::sgvb`, `engine::mcmc`), so an algorithm is a flag of a method, not a
  module beside it.
- Shared numerical helpers (PIP, credible sets, log-weight normalization,
  sigmoid, standardization) live in `stats` and exist once. Before writing a
  helper, look there.
- Lower layers never import higher ones: `io`, `genomics`, `linalg` and `stats`
  do not import methods or `simulation`.
- The library does not depend on `clap`. Argument structs and value enums live
  in the binary (`src/cli/`) and convert into library types with `From`.

## Names

| Kind | Rule |
|---|---|
| Modules | snake_case nouns named for their subject (`plink`, `annotations`, `pip`). Never `util`/`utils`. A name is reused only when a method's module runs an engine of the same name (`susie::sgvb` on `engine::sgvb`, `susie::mcmc` on `engine::mcmc`) or fits the model a data module prepares (`susie::rss` on `summary_stats::rss`). |
| Settings types | `*Params` in the library; `*Args` only for clap structs in the binary. Results are `*Result`. |
| Acronyms | Written as words: `SgvbParams`, `RssSvd`, `LdBlock`, `CaviSusieParams`, `McmcParams`. |
| Fields | Counts `num_*`; variances `*_var`; `max_iter`, `tol`, `learning_rate`, `num_mc_samples`, `seed`. |
| Functions | `read_*` / `write_*` for files, `parse_*` for strings, `simulate_*` for a public simulator, `sample_*` for one random draw, `fit_*` for estimators, `estimate_*` for a statistical estimate that is not a model fit (LD blocks, LDSC intercept, prior variances), `compute_*` for deterministic values. |

## Command line

- Subcommands are `fit-<method>[-<input>]` (`fit-natto`, `fit-susie`,
  `fit-susie-rss`, `fit-regression`) and a single `sim`.
- One spelling per idea across every command, with no aliases:

  | Idea | Flag |
  |---|---|
  | number of effects L | `-L, --num-components` |
  | rSVD rank of an LD block | `--ld-rank` |
  | iterations / tolerance | `--num-iterations`, `--tol` |
  | learning rate | `--learning-rate` |
  | Monte Carlo draws | `--num-mc-samples` (MCMC: `--num-mcmc-samples`) |
  | device | `--device cpu\|cuda\|metal`, `--device-id` |
  | threads | `--jobs` (every fit command; sizes the thread pool) |
  | random seed | `--seed`, only where the randomness can be seeded |
  | model / likelihood / prior | `--model` (fine-mapping model), `--likelihood` (regression), `--prior` (prior family) |
  | input files | no `-file` suffix: `--sumstat`, `--ld-blocks`, `--gff` |
  | output prefix | `-o, --output` (required) |

- Every choice is a `value_enum`; every flag has help text; every argument group
  has a `help_heading`. Groups used by more than one command live in
  `src/cli/common.rs`.

## Outputs

- Every command writes `{out}.parameters.json` with keys `command`, `version`
  and `args` (serialized, not `Debug`), plus a method summary where there is one.
- Fine-mapping methods share one format:
  - `{out}.results.bed.gz`: `#chr start end snp_id [trait] block pip cs
    posterior_mean posterior_se z_marginal`, then method-specific columns.
    - `pip` = 1 − Πₗ(1 − αₗⱼ).
    - `block` is the variant's LD block (its index in the run's block list).
    - `cs` is the credible-set label (`L1`, `L2`, …, or `.`) within the
      block, so (trait, block, cs) names a set; a variant in several sets
      gets the one where its α is largest.
    - `posterior_mean` = Σₗ αₗⱼ bₗⱼ; `posterior_se` =
      √(Σₗ αₗⱼ(bₗⱼ² + sₗⱼ²) − posterior_mean²). For SuSiE, bₗⱼ and sₗⱼ are
      effect l's posterior mean and sd; for NATTO, θⱼ and its IJ se from the
      round that selected effect l.
    - NATTO adds `theta theta_se`: the final round's unshrunk adjusted
      contrast and its IJ se.
  - `{out}.credible_sets.tsv.gz`: `[trait] block cs snp_id alpha cum_alpha`,
    one row per member in decreasing α; (trait, block, cs) names a set.
    SuSiE sets are at 95% coverage and dropped when their members' smallest
    absolute correlation is below 0.5 (susieR's purity filter); NATTO's are
    its selected effects' sets at `--coverage`.
    An effect whose weights on the variants sum to less than 0.5 (the rest on
    SGVB's null slot or BiSuSiE's trait gate) gets no set; otherwise `alpha`
    is its weight normalized over the variants, so a set covers the effect's
    location given it is present.
    With `fit-susie-rss --refine`, `pip` and the posterior columns of the
    refitted variants come from the joint fit, while `cs` and the sets stay
    those of the per-block fits.
- Other tables are `{out}.<what>.parquet`. The variant column is always
  `snp_id`.
- Simulations write `{out}.ground_truth.tsv.gz`, `{out}.pheno.tsv.gz` and
  `{out}.covar.tsv.gz`, each with an `iid` column.

## Errors and logging

- Return `anyhow::Result`, with `.context()` wherever a file is read.
- No `unwrap`/`expect`/`assert!` on user input; keep those for internal
  invariants.
- Each command logs one start line and one finish line.

## Checks before every commit

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Fix warnings; do not silence them with `#[allow]`.
