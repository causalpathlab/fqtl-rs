//! Simulated genotypes: admixed dosages in independent LD blocks (the
//! default), or a Wright–Fisher forward simulation.

pub mod admixture;
pub mod wright_fisher;

pub use admixture::{simulate_admixture, Admixed, AdmixtureParams, Ancestry};
pub use wright_fisher::{simulate_wright_fisher, WrightFisherParams};
