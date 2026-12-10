mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_avx512::{FFT64Avx512EncodingTable, NTT4x30Avx512};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT4x30Avx512, FFT64Avx512EncodingTable>(c, "avx512");
    #[cfg(feature = "avx512-rayon")]
    common::bench_blocks::<poulpy_cpu_avx512::NTT4x30Avx512Rayon, FFT64Avx512EncodingTable>(
        c,
        "avx512-rayon",
    );
}

criterion_group!(benches, blocks);
criterion_main!(benches);
