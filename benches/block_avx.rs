mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_avx::{FFT64AvxEncodingTable, NTT4x30Avx};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT4x30Avx, FFT64AvxEncodingTable>(c, "avx");
    #[cfg(feature = "avx-rayon")]
    common::bench_blocks::<poulpy_cpu_avx::NTT4x30AvxRayon, FFT64AvxEncodingTable>(c, "avx-rayon");
}

criterion_group!(benches, blocks);
criterion_main!(benches);
