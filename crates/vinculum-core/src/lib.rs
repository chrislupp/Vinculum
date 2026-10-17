//! Shared indexed models and sparse/dense linear algebra for the Rust solvers.
#![forbid(unsafe_code)]

pub mod coloring;
pub mod matrix;
pub mod model;
pub use coloring::{Coloring, Direction};
pub use faer::{Mat, MatMut};
pub use matrix::{Factorization, Matrix};
pub use model::{Model, Partial, Variable};
pub use nalgebra::DMatrix;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub fn require(condition: bool, message: &str) -> Result<(), Error> {
    if condition {
        Ok(())
    } else {
        Err(Error(message.into()))
    }
}
