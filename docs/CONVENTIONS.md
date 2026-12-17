# Conventions

Rules for names, files and outputs in `fqtl-rs`. The 0.2 refactor brings the
existing code in line with them; new code follows them from the start.

## Library layout

- Fine-mapping methods are peers at the top level: `natto`, `susie`,
  `regression`. An algorithm is a flag of a method, not a module beside it:
  the inference a method runs lives with that method (`regression::sgvb`,
  `susie::mcmc::gibbs`) until a second method needs it.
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
| Modules | snake_case nouns named for their subject (`plink`, `annotations`, `pip`). Never `util`/`utils`. A name is reused only when a method's module fits the model a data module prepares (`susie::rss` on `summary_stats::rss`). |
| Settings types | `*Params` in the library; `*Args` only for clap structs in the binary. Results are `*Result`. |
| Acronyms | Written as words: `RssSvd`, `LdBlock`, `IbssParams`, `McmcFitParams`. |
| Fields | Counts `num_*`; variances `*_var`; `max_iter`, `tol`, `learning_rate`, `num_mc_samples`, `seed`. |
| Functions | `read_*` / `write_*` for files, `parse_*` for strings, `simulate_*` for a public simulator, `sample_*` for one random draw, `fit_*` for estimators, `estimate_*` for a statistical estimate that is not a model fit (LD blocks, LDSC intercept, a prior variance), `compute_*` for deterministic values. |

## Command line

- Subcommands are `fit-<method>[-<input>]` (`fit-natto`, `fit-mtnatto`, `fit-susie`,
  `fit-mtsusie`, `fit-susie-rss`, `fit-regression`) and a single `sim`.
- One spelling per idea across every command, with no aliases:

  | Idea | Flag |
  |---|---|
  | number of effects L | `-L, --num-components` |
  | rank of an LD block's SVD | `--ld-svd-rank` |
  | rank used to find the LD blocks | `--block-rank` |
  | iterations / tolerance | `--num-iterations`, `--tol` |
  | learning rate | `--learning-rate` |
  | Monte Carlo draws | `--num-mc-samples` (MCMC: `--num-mcmc-samples`) |
  | device | `--device cpu\|cuda\|metal`, `--device-id` (SGVB: fit-regression) |
  | threads | `--threads` (every fit command; sizes the thread pool) |
  | random seed | `--seed`, only where the randomness can be seeded |
  | model / likelihood | `--model` (regression mean model), `--likelihood` (regression) |
  | a step another command runs on its own | that command's flag with its name before it: `--impute-ridge` in a fit, `--ridge` in `impute` |
  | input files | no `-file` suffix: `--sumstat`, `--ld-blocks`, `--genes` |
  | output prefix | `-o, --output` (required) |

- Every choice is a `value_enum`; every flag has help text; every argument group
  has a `help_heading`. A flag with a valid range says so with a value parser
  (`at_least`, `positive`, `non_negative` in `src/cli/common.rs`), so clap
  rejects a bad value with the flag's name before anything runs. Groups used by more than one command live in
  `src/cli/common.rs`.

## Outputs

- Every command writes `{out}.parameters.json` with keys `command`, `version`,
  `run_key` and `args` (serialized, not `Debug`; keyed by long flag name,
  defaults included), then the run's own summary. A command's `run` returns
  that summary and `main` writes the file, so no command writes it itself.
  `main` also creates the file, empty, before the run starts: that claims the
  prefix (`cli/claim.rs`). No file is ever overwritten: the claim fails if one
  that the command writes is there, so `Commands::files` must list them all.
  A failed run removes what it wrote; a killed run's files make way for the
  next run on the prefix.
- `run_key` hashes the command, version, arguments (but `output`, `shard` and
  `threads`) and the size and mtime of each input file; the shards of one run
  share it, and `merge` checks it. An argument that takes a finished run's
  prefix goes in `RUN_PREFIX_ARGS` (`io/results.rs`), so the key follows that run;
  not `merge`'s shards, as a merged run keeps their key.
- A fit command with `--shard I/N` writes under `{out}.shard-I-of-N`, and its
  files must merge by block: every table a fine-mapping command writes is
  parquet with a `block` column, rows in block order, one row group per block
  (`io::parquet::TableWriter` refuses anything else), so `merge` copies whole
  row groups as they are on disk.
- Tables record their format in the parquet metadata (`fqtl.format`,
  `io::parquet::FORMAT_VERSION`); change a column's meaning or type, and
  raise it. `merge` refuses tables of different formats.
- Chromosome names have one form (`genomics::coordinates::canonical_chr`): no
  `chr` prefix, `X`, `Y`, `XY` (pseudo-autosomal) and `MT`, with PLINK's
  human codes 23–26 read as those. The `.bim` reader converts, every
  comparison goes through it, and outputs carry it.
- Fine-mapping methods share one format, parquet, one row group per LD
  block, with bloom filters on `snp_id` and `trait`:
  - `{out}.results.parquet`: `chr pos snp_id [trait] block pip cs
    posterior_mean posterior_se z_marginal`, then method-specific columns
    (`io::results::results_schema`).
    - `pos` is the `.bim` position (1-based).
    - `pip` = 1 − Πₗ(1 − αₗⱼ).
    - `z_marginal` is NaN for a variant that could not be tested on the trait.
    - `block` is the variant's LD block (its index in the run's block list).
    - `cs` is the number (1, 2, …) of the effect whose credible set holds the
      variant, null for none, within the block, so (trait, block, cs) names
      a set; a variant in several sets gets the one where its α is largest.
    - `posterior_mean` = Σₗ αₗⱼ bₗⱼ, with bₗⱼ and sₗⱼ effect l's posterior
      mean and sd (SuSiE) or θⱼ and its IJ se from the round that selected
      effect l (NATTO; with `--estimator aipw`, the default, from one
      expected outcome shared by both arms, as are the selection z and every
      per-round statistic in NATTO's history table).
      `posterior_se` is susieR's `susie_get_posterior_sd` for both methods:
      √(Σₗ [αₗⱼ(bₗⱼ² + sₗⱼ²) − (αₗⱼbₗⱼ)²]) (the effects independent a
      posteriori).
    - fit-susie and fit-mtsusie report them per allele (susieR's `coef`);
      fit-susie-rss per sd of the genotype.
    - In fit-mtsusie and fit-mtnatto a trait's αₗⱼ is the probability that effect l is on
      variant j and acts on that trait, and effect l has a set there only if
      these sum to the coverage. `cs` is the same effect on every trait. It
      adds `pip_any`: the probability that the variant acts on some trait.
    - NATTO adds `theta theta_se`: the unshrunk contrast adjusted for the
      selected effects other than the variant's own, and its IJ se. The contrast
      is the one tested, overlap-weighted: an effect that varies with the
      covariates is averaged with weight e(1 − e), e the propensity.
    - NATTO's history table has the first round (adjusted for the covariates
      alone), the round that selected each effect (for the others too) and the
      last (for all). A selected variant has nothing left to estimate in the
      last: its own genotype is among the covariates.
  - `{out}.credible_sets.parquet`: `[trait] block cs snp_id alpha cum_alpha`,
    one row per member in decreasing α; (trait, block, cs) names a set.
    SuSiE sets are at 95% coverage and dropped when their members' smallest
    absolute correlation is below 0.5 (susieR's purity filter); NATTO's are
    its selected effects' sets at `--coverage`. As susieR's `susie_get_cs`, an
    inactive IBSS effect (prior variance at most 1e-9) has no set and no part
    in `pip`, and a set with the same members as an earlier effect's is listed
    once, under the earlier label.
  - `{out}.effects.parquet` (NATTO): `trait block cs snp_id trait_prob mode
    w_0_12 w_01_2 w_1_02 w_additive effect_1 effect_1_se effect_2v1
    effect_2v1_se effect_2 effect_2_se`, one row per selected effect and fitted
    trait, at the effect's top variant.
    - `trait_prob` = Σⱼ αₗⱼγₗⱼₜ / Σⱼ αₗⱼ, the probability that the effect acts
      on the trait, given that it is there; 1 in fit-natto. An effect below the
      coverage on a trait has no set there, only this row.
    - `w_*` are the posterior weights of the modes of action, over all the
      traits of the fit: the splits 0 | 1, 2 copies, 0, 1 | 2 and 1 | 0, 2, and
      an additive effect, which only `--pip nested` weighs (else NaN). `mode`
      is the heaviest (`0|12`, `01|2`, `1|02`, `additive`), empty where several
      are as heavy: with a genotype too rare to judge, they are the same.
    - With `--pip nested` the PIP is over these modes, an effect acting in one
      of them on all its traits. None or two copies too rare for a contrast of
      their own (`--min-arm`, `--min-arm-ess`) count as one copy.
    - `effect_1`, `effect_2v1` and `effect_2` are the trait's difference between
      one copy of A1 and none, two and one, and two and none, with their IJ se;
      NaN where too few individuals have either. Where too few have two copies,
      `effect_1` is of one or two against none, and where too few have none,
      `effect_2v1` is of two against one or none.
- `switch` writes `{out}.results.parquet` and `{out}.credible_sets.parquet` with the rows of
  one of its two fits for each trait in each LD block, and a last column `fit` (`single` or
  `multi`) naming it; columns that only the multi-trait fit has (`pip_any`) are left out, and
  the fit's other tables stay with the fit. In a credible set with `fit` = `single`, `cs` numbers
  that trait's own effects. `{out}.shared_sets.parquet` has `block trait_1 cs_1 trait_2 cs_2
  log_bf`: two traits' single-trait sets with a variant in common, and the natural log of the
  Bayes factor of one shared causal variant against two distinct ones, a lower bound since
  weight outside the sets counts as not in common. Each trait's causal variant is one of those
  tested for it, and with the same single variant tested for both the Bayes factor is infinite.
  Two sets with no variant in common have no row.
- Other tables are `{out}.<what>.parquet`. The variant column is always
  `snp_id`.
- Simulations write `{out}.ground_truth.tsv.gz`, `{out}.pheno.tsv.gz` and
  `{out}.covar.tsv.gz`, each with an `iid` column.

## Errors and logging

- Return `anyhow::Result`, with `.context()` wherever a file is read.
- No `unwrap`/`expect`/`assert!` on user input; keep those for internal
  invariants.
- Each command logs one start line and one finish line (written by `main`).
- Logs go to stderr (`log`/`env_logger`), never stdout: `fqtl mcp` speaks
  JSON-RPC on stdout, and its jobs' output goes to `{out}.log`.

## Checks before every commit

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Fix warnings; do not silence them with `#[allow]`.
