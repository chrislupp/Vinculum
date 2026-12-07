//! Shared indexed models, sparse/dense storage, LU factorizations, and seed
//! coloring for the Vinculum derivative solvers.
//!
//! Names are resolved at API boundaries; every numerical kernel in this crate
//! works on integer indices.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod coloring;
mod error;
pub mod factor;
pub mod matrix;
pub mod model;
pub mod scc;

pub use coloring::{Coloring, Direction, Pattern};
pub use error::{require, Error, ErrorKind};
pub use factor::{BlockStructure, Factorization, LuMethod, SparseSymbolic};
pub use faer::{Mat, MatMut, MatRef, Par};
pub use matrix::{Layout, Matrix};
pub use model::{Discipline, Model, Partial, PartialId, Variable};
pub use nalgebra::DMatrix;

/// Threads used by a solve: `1` is sequential, `0` means all available
/// cores, and any other value is an explicit thread count.
pub fn resolve_threads(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// faer parallelism for a resolved thread count.
pub fn parallelism(threads: usize) -> Par {
    match resolve_threads(threads) {
        0 | 1 => Par::Seq,
        n => Par::rayon(n),
    }
}

/// Run `f` inside a dedicated rayon pool when more than one thread is
/// requested, so nested parallel kernels stay within the requested budget.
pub struct ThreadPool {
    pool: Option<rayon::ThreadPool>,
    threads: usize,
}

impl ThreadPool {
    /// Pool for `threads` (see [`resolve_threads`]).
    pub fn new(threads: usize) -> Result<Self, Error> {
        let threads = resolve_threads(threads);
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| Error::new(ErrorKind::Backend, format!("thread pool: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self { pool, threads })
    }
    /// Process-wide pool for `threads`, created on first use and shared by
    /// every solver requesting the same resolved thread count. Sequential
    /// requests return a pool-free handle without locking.
    pub fn shared(threads: usize) -> Result<std::sync::Arc<Self>, Error> {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, OnceLock};
        static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
        static SEQUENTIAL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
        let threads = resolve_threads(threads);
        if threads <= 1 {
            return Ok(SEQUENTIAL
                .get_or_init(|| {
                    Arc::new(Self {
                        pool: None,
                        threads: 1,
                    })
                })
                .clone());
        }
        let mut pools = POOLS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = pools.get(&threads) {
            return Ok(pool.clone());
        }
        let pool = Arc::new(Self::new(threads)?);
        pools.insert(threads, pool.clone());
        Ok(pool)
    }
    /// Resolved thread count.
    pub fn threads(&self) -> usize {
        self.threads
    }
    /// faer parallelism matching this pool.
    pub fn par(&self) -> Par {
        if self.threads > 1 {
            Par::rayon(self.threads)
        } else {
            Par::Seq
        }
    }
    /// Execute `f` on this pool (inline when sequential).
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }
}
