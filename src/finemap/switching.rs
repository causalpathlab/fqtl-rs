//! Switching between a trait's single-trait and multi-trait result, after
//! both fits of one method are done: neither fit changes.
//!
//! A multi-trait fit gains from causal variants that traits share, and loses
//! when each trait has its own. So the single-trait fits' credible sets are
//! compared first, in each LD block: do two traits' sets hold one shared causal
//! variant, or a distinct one for each? With a and b the two effects' posterior
//! weights, p₁ and p₂ the numbers of variants tested for each trait, p₁₂ that
//! of the variants tested for both, and every configuration equally likely,
//! the Bayes factor of the first against the second is
//!
//! BF = (1/p₁₂) Σⱼ aⱼbⱼ / ((1/(p₁p₂ − p₁₂)) Σⱼ≠ₖ aⱼbₖ)
//!    = (p₁p₂ − p₁₂)/p₁₂ · S / (1 − S),  S = Σⱼ aⱼbⱼ,
//!
//! coloc's H4 against H3 (Giambartolomei et al., 2014); with the same p
//! variants tested for both, it is (p − 1) S / (1 − S). The fits write no
//! weight outside the credible sets, so that weight counts as not in common:
//! S, and with it BF, is a lower bound, whatever the sets' coverage. Rescaling
//! the sets' weights to sum to 1 would overstate it. Two sets are taken as
//! shared when BF > 1, so two with no variant in common never are. With the
//! same single variant tested for both, no two are distinct: BF is infinite.

use crate::io::parquet::{
    ensure_format, read_table, row_groups, ColumnData, ColumnType, Table, TableWriter,
};
use crate::io::results::{credible_sets_schema, output_path, CREDIBLE_SETS_FILE, RESULTS_FILE};
use anyhow::{bail, ensure, Context, Result};
use log::warn;
use rustc_hash::FxHashMap as HashMap;

/// The Bayes factors behind a switched run's choices:
/// `{out}.shared_sets.parquet`.
pub const SHARED_SETS_FILE: &str = "shared_sets.parquet";

/// One trait's credible set in an LD block.
pub struct TraitSet {
    trait_idx: usize,
    cs: i32,
    /// `(variant, weight)` of the members whose identity is known.
    weights: Vec<(usize, f64)>,
}

impl TraitSet {
    /// Trait `trait_idx`'s set number `cs`, of `(variant, alpha)` members. A
    /// member that is `None` cannot be told from another variant of its name:
    /// it is in common with no other set's.
    pub fn new(trait_idx: usize, cs: i32, members: Vec<(Option<usize>, f64)>) -> Self {
        let known = (members.into_iter()).filter_map(|(v, alpha)| Some((v?, alpha)));
        Self {
            trait_idx,
            cs,
            weights: known.collect(),
        }
    }
}

/// The variants of an LD block tested for one trait, so those that could be
/// causal for it, as bits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tested(Vec<u64>);

impl Tested {
    fn insert(&mut self, variant: usize) {
        let word = variant / 64;
        if self.0.len() <= word {
            self.0.resize(word + 1, 0);
        }
        self.0[word] |= 1 << (variant % 64);
    }

    /// The number of variants tested for both traits.
    fn num_common(&self, other: &Self) -> usize {
        (self.0.iter().zip(&other.0))
            .map(|(a, b)| (a & b).count_ones() as usize)
            .sum()
    }
}

impl FromIterator<usize> for Tested {
    fn from_iter<I: IntoIterator<Item = usize>>(variants: I) -> Self {
        let mut tested = Self::default();
        variants.into_iter().for_each(|v| tested.insert(v));
        tested
    }
}

/// Two sets of different traits, as indices into the sets compared.
pub struct SetPair {
    pub sets: (usize, usize),
    /// Natural log of the Bayes factor of one shared causal variant against
    /// two distinct ones, a lower bound; infinite if both effects are on the
    /// same variant for certain, or no second one was tested.
    pub log_bf: f64,
}

/// The pairs of `sets` of different traits with a variant in common, in
/// order; a pair with none in common counts as distinct. `tested` has each
/// trait's tested variants; a set's members count as tested for its trait.
pub fn compare_sets(sets: &[TraitSet], mut tested: Vec<Tested>) -> Vec<SetPair> {
    for set in sets {
        for &(variant, _) in &set.weights {
            tested[set.trait_idx].insert(variant);
        }
    }
    let num_tested: Vec<usize> = tested.iter().map(|t| t.num_common(t)).collect();
    let log_bf = |t: usize, u: usize, s: f64| {
        let shared = tested[t].num_common(&tested[u]);
        let distinct = num_tested[t] * num_tested[u] - shared;
        if s < 1.0 && distinct > 0 {
            (distinct as f64 / shared as f64 * s / (1.0 - s)).ln()
        } else {
            f64::INFINITY
        }
    };
    let mut sets_of: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
    let mut pairs = Vec::new();
    for (b, set) in sets.iter().enumerate() {
        // S with each earlier set
        let mut overlap: HashMap<usize, f64> = HashMap::default();
        for &(variant, weight) in &set.weights {
            let earlier = sets_of.entry(variant).or_default();
            for &(a, other) in earlier.iter() {
                if sets[a].trait_idx != set.trait_idx {
                    *overlap.entry(a).or_default() += weight * other;
                }
            }
            earlier.push((b, weight));
        }
        pairs.extend(overlap.into_iter().map(|(a, s)| SetPair {
            sets: (a, b),
            log_bf: log_bf(sets[a].trait_idx, set.trait_idx, s),
        }));
    }
    pairs.sort_unstable_by_key(|pair| pair.sets);
    pairs
}

/// Which fit a trait's result in an LD block comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    SingleTrait,
    MultiTrait,
}

impl Fit {
    fn name(self) -> &'static str {
        match self {
            Fit::SingleTrait => "single",
            Fit::MultiTrait => "multi",
        }
    }
}

/// The fit each of `num_traits` traits takes in an LD block, from its
/// single-trait credible sets and their comparison: the multi-trait one if a
/// set of its own is shared with another trait, the single-trait one if it
/// has sets and none is. A trait without a set goes by the others: the
/// multi-trait fit if any two of them share, else its own.
pub fn choose_fits(sets: &[TraitSet], pairs: &[SetPair], num_traits: usize) -> Vec<Fit> {
    let mut has_set = vec![false; num_traits];
    for set in sets {
        has_set[set.trait_idx] = true;
    }
    let mut shares = vec![false; num_traits];
    for pair in pairs.iter().filter(|pair| pair.log_bf > 0.0) {
        shares[sets[pair.sets.0].trait_idx] = true;
        shares[sets[pair.sets.1].trait_idx] = true;
    }
    let any_share = shares.contains(&true);
    (0..num_traits)
        .map(|t| {
            if shares[t] || (!has_set[t] && any_share) {
                Fit::MultiTrait
            } else {
                Fit::SingleTrait
            }
        })
        .collect()
}

/// How many traits took each fit, over all LD blocks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SwitchCounts {
    pub num_blocks: usize,
    pub num_single_trait: usize,
    pub num_multi_trait: usize,
}

/// Write the results and credible sets of the runs `single` and `multi` (the
/// output prefixes of a single-trait and a multi-trait fit of one method on
/// the same data) to `{out}.*`: each trait's rows in an LD block are those of
/// the fit [`choose_fits`] gives it, which the added column `fit` names. The
/// comparisons go to [`SHARED_SETS_FILE`].
pub fn switch_fits(single: &str, multi: &str, out: &str) -> Result<SwitchCounts> {
    for file in [RESULTS_FILE, CREDIBLE_SETS_FILE] {
        ensure_format(&output_path(single, file))?;
        ensure_format(&output_path(multi, file))?;
    }
    let groups = row_groups(&output_path(single, RESULTS_FILE), None)?;
    let columns = groups.schema();
    let columns: Vec<(&str, ColumnType)> = columns.iter().map(|(n, ty)| (&**n, *ty)).collect();
    // the multi-trait fit has columns of its own
    let names: Vec<&str> = columns.iter().map(|c| c.0).collect();
    let mut multi_groups = row_groups(&output_path(multi, RESULTS_FILE), Some(&names))?;
    let mut set_tables = [
        read_table(&output_path(single, CREDIBLE_SETS_FILE))?,
        read_table(&output_path(multi, CREDIBLE_SETS_FILE))?,
    ];
    let set_rows = [
        rows_by_block(&set_tables[0])?,
        rows_by_block(&set_tables[1])?,
    ];

    let mut results = writer(&output_path(out, RESULTS_FILE), &columns)?;
    let mut credible = writer(
        &output_path(out, CREDIBLE_SETS_FILE),
        &credible_sets_schema(&["trait"]),
    )?;
    let shared_columns = [
        ("block", ColumnType::I32),
        ("trait_1", ColumnType::Str),
        ("cs_1", ColumnType::I32),
        ("trait_2", ColumnType::Str),
        ("cs_2", ColumnType::I32),
        ("log_bf", ColumnType::F32),
    ];
    let mut shared = TableWriter::create(
        &output_path(out, SHARED_SETS_FILE),
        &shared_columns,
        &["trait_1", "trait_2"],
    )?;

    let differ = || {
        format!(
            "{single} and {multi} are not of the same variants and traits: give a single-trait \
             and a multi-trait fit of the same genotypes, LD blocks and traits"
        )
    };
    let mut counts = SwitchCounts::default();
    let mut num_unknown = 0;
    for group in groups {
        let mut group = group?;
        let mut other = multi_groups.next().with_context(differ)??;
        let same = |name: &str| column(&group, name).ok() == column(&other, name).ok();
        ensure!(
            ["chr", "pos", "snp_id", "trait", "block"]
                .into_iter()
                .all(same),
            differ()
        );
        let block = Block::new(&group)?;
        let sets_here = |k: usize| {
            set_rows[k]
                .get(&block.number)
                .map_or(&[][..], Vec::as_slice)
        };
        let sets = block.sets(&set_tables[0], sets_here(0))?;
        let pairs = compare_sets(&sets, block.tested.clone());
        let known: usize = sets.iter().map(|set| set.weights.len()).sum();
        num_unknown += sets_here(0).len() - known;
        let fits = choose_fits(&sets, &pairs, block.traits.len());

        // by trait, each one's sets in the order of its fit's table
        let mut rows: Vec<(usize, Fit, usize)> = Vec::new();
        for (k, fit) in [Fit::SingleTrait, Fit::MultiTrait].into_iter().enumerate() {
            let traits = text(&set_tables[k], "trait")?;
            for &i in sets_here(k) {
                let t = block.trait_idx(&traits[i])?;
                rows.extend((fits[t] == fit).then_some((t, fit, i)));
            }
        }
        rows.sort_by_key(|&(t, ..)| t);
        let rows = rows.into_iter().map(|(_, fit, i)| (fit, i)).collect();
        let [single, multi] = &mut set_tables;
        write(&mut credible, [single, multi], rows)?;

        let side = |of: fn(&SetPair) -> usize| {
            let sets: Vec<&TraitSet> = pairs.iter().map(|pair| &sets[of(pair)]).collect();
            let names = sets.iter().map(|s| block.traits[s.trait_idx].into());
            let numbers = sets.iter().map(|s| s.cs);
            (
                ColumnData::Str(names.collect()),
                ColumnData::I32(numbers.collect()),
            )
        };
        let ((trait_1, cs_1), (trait_2, cs_2)) = (side(|p| p.sets.0), side(|p| p.sets.1));
        let log_bf = pairs.iter().map(|pair| pair.log_bf as f32).collect();
        let blocks = ColumnData::I32(vec![block.number; pairs.len()]);
        let pairs = [
            blocks,
            trait_1,
            cs_1,
            trait_2,
            cs_2,
            ColumnData::F32(log_bf),
        ];
        shared.write_row_group(&pairs.each_ref().map(ColumnData::as_column))?;

        // last: it takes the rows out of the tables that `block` reads
        let rows = block.trait_of_row.iter().enumerate();
        let rows = rows.map(|(i, &t)| (fits[t], i)).collect();
        write(&mut results, [&mut group, &mut other], rows)?;

        let multi = fits.iter().filter(|&&fit| fit == Fit::MultiTrait).count();
        counts.num_blocks += 1;
        counts.num_multi_trait += multi;
        counts.num_single_trait += fits.len() - multi;
    }
    ensure!(multi_groups.next().is_none(), differ());
    if num_unknown > 0 {
        warn!(
            "{num_unknown} variants of credible sets have the name of another variant of their LD \
             block, so they count as in common with no other trait's set: to compare them, fit \
             genotypes whose variants have names of their own"
        );
    }
    results.close()?;
    credible.close()?;
    shared.close()?;
    Ok(counts)
}

/// One LD block of a results table.
struct Block<'a> {
    number: i32,
    /// Each trait's variants with a z-score.
    tested: Vec<Tested>,
    /// The traits, in the order of their first rows.
    traits: Vec<&'a str>,
    /// Each trait's index in `traits`.
    trait_index: HashMap<&'a str, usize>,
    trait_of_row: Vec<usize>,
    /// Each variant name's index, `None` if several variants have it.
    variants: HashMap<&'a str, Option<usize>>,
}

impl<'a> Block<'a> {
    fn new(group: &'a Table) -> Result<Self> {
        let ColumnData::I32(blocks) = column(group, "block")? else {
            bail!("the block column is not an integer's");
        };
        let mut traits: Vec<&str> = Vec::new();
        let mut trait_index: HashMap<&str, usize> = HashMap::default();
        let trait_of_row: Vec<usize> = (text(group, "trait")?.iter())
            .map(|name| {
                *trait_index.entry(name).or_insert_with(|| {
                    traits.push(name);
                    traits.len() - 1
                })
            })
            .collect();
        let ColumnData::F32(z) = column(group, "z_marginal")? else {
            bail!("the z_marginal column is not a number's");
        };
        // by variant, and then by trait: as many rows for each variant
        let names = text(group, "snp_id")?.chunks(traits.len());
        let mut variants: HashMap<&str, Option<usize>> = HashMap::default();
        for (j, names) in names.enumerate() {
            (variants.entry(&names[0]))
                .and_modify(|v| *v = None)
                .or_insert(Some(j));
        }
        let mut tested = vec![Tested::default(); traits.len()];
        for (j, z) in z.chunks(traits.len()).enumerate() {
            for (tested, _) in tested.iter_mut().zip(z).filter(|(_, z)| !z.is_nan()) {
                tested.insert(j);
            }
        }
        Ok(Self {
            number: blocks[0],
            tested,
            traits,
            trait_index,
            trait_of_row,
            variants,
        })
    }

    fn trait_idx(&self, name: &str) -> Result<usize> {
        (self.trait_index.get(name).copied())
            .with_context(|| format!("LD block {}: no results for trait {name}", self.number))
    }

    /// The credible sets in `rows` of `table`.
    fn sets(&self, table: &Table, rows: &[usize]) -> Result<Vec<TraitSet>> {
        let (traits, names) = (text(table, "trait")?, text(table, "snp_id")?);
        let (ColumnData::I32(cs), ColumnData::F32(alpha)) =
            (column(table, "cs")?, column(table, "alpha")?)
        else {
            bail!("the cs or the alpha column is not a number's");
        };
        (rows.chunk_by(|&i, &k| (&traits[i], cs[i]) == (&traits[k], cs[k])))
            .map(|set| {
                let members = (set.iter())
                    .map(|&i| {
                        let variant = self.variants.get(&*names[i]).with_context(|| {
                            format!("LD block {}: no results for {}", self.number, names[i])
                        })?;
                        Ok((*variant, f64::from(alpha[i])))
                    })
                    .collect::<Result<_>>()?;
                Ok(TraitSet::new(
                    self.trait_idx(&traits[set[0]])?,
                    cs[set[0]],
                    members,
                ))
            })
            .collect()
    }
}

fn column<'a>(table: &'a Table, name: &str) -> Result<&'a ColumnData> {
    let found = table.iter().find(|(n, _)| &**n == name);
    found
        .map(|(_, c)| c)
        .with_context(|| format!("no {name} column"))
}

fn text<'a>(table: &'a Table, name: &str) -> Result<&'a [Box<str>]> {
    match column(table, name)? {
        ColumnData::Str(values) => Ok(values),
        _ => bail!("the {name} column is not text"),
    }
}

/// The rows of each LD block of a credible-sets table, in order.
fn rows_by_block(table: &Table) -> Result<HashMap<i32, Vec<usize>>> {
    let ColumnData::I32(blocks) = column(table, "block")? else {
        bail!("the block column is not an integer's");
    };
    let mut rows: HashMap<i32, Vec<usize>> = HashMap::default();
    for (i, &block) in blocks.iter().enumerate() {
        rows.entry(block).or_default().push(i);
    }
    Ok(rows)
}

/// A table of `columns` and `fit`.
fn writer(path: &str, columns: &[(&str, ColumnType)]) -> Result<TableWriter> {
    let schema = [columns, &[("fit", ColumnType::Str)]].concat();
    TableWriter::create(path, &schema, &["snp_id", "trait"])
}

/// Write `rows`, each a row of the named fit's table (`[single, multi]`), as
/// a row group. The values are moved out of the tables, not copied, so a row
/// can be written once.
fn write(writer: &mut TableWriter, tables: [&mut Table; 2], rows: Vec<(Fit, usize)>) -> Result<()> {
    fn pick<T: Default>(single: &mut [T], multi: &mut [T], rows: &[(Fit, usize)]) -> Vec<T> {
        (rows.iter())
            .map(|&(fit, i)| match fit {
                Fit::SingleTrait => std::mem::take(&mut single[i]),
                Fit::MultiTrait => std::mem::take(&mut multi[i]),
            })
            .collect()
    }
    use ColumnData::{OptI32, Str, F32, I32, I64};
    let [single, multi] = tables;
    let mut columns = (single.iter_mut().zip(multi))
        .map(|((name, single), (_, multi))| {
            Ok(match (single, multi) {
                (Str(s), Str(m)) => Str(pick(s, m, &rows)),
                (F32(s), F32(m)) => F32(pick(s, m, &rows)),
                (I32(s), I32(m)) => I32(pick(s, m, &rows)),
                (I64(s), I64(m)) => I64(pick(s, m, &rows)),
                (OptI32(s), OptI32(m)) => OptI32(pick(s, m, &rows)),
                _ => bail!("the fits' {name} columns are of different types"),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    columns.push(Str(rows.iter().map(|row| row.0.name().into()).collect()));
    writer.write_row_group(
        &columns
            .iter()
            .map(ColumnData::as_column)
            .collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests;
