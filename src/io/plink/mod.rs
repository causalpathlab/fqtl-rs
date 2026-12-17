//! PLINK BED/BIM/FAM reading and writing.
pub mod input;
pub mod reader;
pub mod writer;

pub use input::{read_genotypes, GenotypeInputParams};
pub use reader::{BedReader, PlinkBed};
pub use writer::{write_plink, PLINK_FILES};

/// A BED file's first bytes: the magic `0x6C 0x1B` ('l', ESC), then `0x01`
/// for SNP-major order, the only order fqtl reads and writes.
const BED_MAGIC: [u8; 3] = [0x6C, 0x1B, 0x01];
