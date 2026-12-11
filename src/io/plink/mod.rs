//! PLINK BED/BIM/FAM reading and writing.
pub mod input;
pub mod reader;
pub mod writer;

pub use input::{read_genotypes, GenotypeInputParams};
pub use reader::{BedReader, PlinkBed};
pub use writer::write_plink;
