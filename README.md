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

- **`sim-geno`** — Wright-Fisher forward simulation of genotypes → PLINK BED
- **`sim-sumstat`** — multi-trait GWAS summary statistics with LD structure
- **`sim-mediation`** — SNP → expression → phenotype with confounders
- **`sim-natto`** — 0/1/2 dosages with ancestry confounding, LD and non-additive effects

### Fine-mapping and regression

- **`fit-natto`** — NATTO: nuisance-adjusted causal selection of 0/1/2 variants (individual-level)
- **`fit-susie`** — SuSiE on individual-level genotypes and a phenotype, per LD block
  (`--algorithm cavi|sgvb`; covariates are regressed out of the phenotype)
- **`fit-susie-rss`** — SuSiE from GWAS z-scores and an LD reference panel
  (`--algorithm sgvb|mcmc`; `--prs` predicts phenotypes by ridge PRS, then fits SuSiE on them
  with `cavi` or `sgvb`)
- **`fit-regression`** — generic SGVB regression
  (`--likelihood gaussian|poisson|negbin` × `--model gaussian|susie`)

Flags mean the same thing in every command: `-L/--num-components`, `--num-iterations`,
`--learning-rate`, `--num-mc-samples`, `--device`/`--device-id`, `--jobs`, `-o/--output`.
See `docs/CONVENTIONS.md`.

I/O focuses on PLINK filesets, delimited/parquet matrices, interval BED, and GFF/GTF.
Single-cell count / pseudobulk paths are out of scope.

```bash
fqtl --help
```

## License

MIT
