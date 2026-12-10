mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_portable::{NTT4x30Portable, ckks_encoding::EncodingFFTTable};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT4x30Portable, EncodingFFTTable<f64>>(c, "ref");
}

criterion_group!(benches, blocks);
criterion_main!(benches);
