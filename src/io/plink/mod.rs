//! PLINK BED/BIM/FAM reading and writing.
pub mod reader;
pub mod writer;

pub use reader::{BedReader, PlinkBed};
pub use writer::write_plink;
