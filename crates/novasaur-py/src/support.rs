//! Thread pools, shared output buffers and Python errors.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub fn run_with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    if threads == 0 {
        f()
    } else {
        static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
        let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
        let pool = {
            let mut guard = map.lock().expect("rayon pool cache lock poisoned");
            guard
                .entry(threads)
                .or_insert_with(|| {
                    Arc::new(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(threads)
                            .build()
                            .expect("failed to build rayon pool"),
                    )
                })
                .clone()
        };
        pool.install(f)
    }
}

pub fn bad(message: &str) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// A pointer that worker threads may use to write disjoint elements.
pub struct Out<T>(pub *mut T);

unsafe impl<T: Send> Sync for Out<T> {}

unsafe impl<T: Send> Send for Out<T> {}

impl<T> Out<T> {
    /// SAFETY: `start..start + len` must lie in the buffer and no other thread may use it.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, start: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
    /// SAFETY: `i` must lie in the buffer and no other thread may write it.
    pub unsafe fn put(&self, i: usize, v: T) {
        *self.0.add(i) = v;
    }
}

/// Runs `f(start, len)` over blocks of a level on the call's own worker pool.
pub fn blocks(threads: usize, n: usize, block: usize, f: impl Fn(usize, usize) + Sync) {
    if threads == 1 || n <= block {
        let mut i = 0;
        while i < n {
            f(i, block.min(n - i));
            i += block;
        }
    } else {
        run_with_threads(threads, || {
            (0..n.div_ceil(block)).into_par_iter().for_each(|b| {
                let i = b * block;
                f(i, block.min(n - i));
            })
        });
    }
}
