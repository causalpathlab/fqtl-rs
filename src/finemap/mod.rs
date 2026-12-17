//! Fine-mapping shared by every method: the per-block runner ([`blocks`]),
//! per-block results ([`result`]), the shared output files ([`output`]), and
//! the choice between two finished fits ([`switching`]).

pub mod blocks;
pub mod output;
pub mod result;
pub mod switching;
