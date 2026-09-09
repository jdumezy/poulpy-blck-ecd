mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_avx512::{FFT64Avx512ReimTable, NTT3x42Ifma};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT3x42Ifma, FFT64Avx512ReimTable>(c, "ifma");
    #[cfg(feature = "ifma-rayon")]
    common::bench_blocks::<poulpy_cpu_avx512::NTT3x42IfmaRayon, FFT64Avx512ReimTable>(
        c,
        "ifma-rayon",
    );
}

criterion_group!(benches, blocks);
criterion_main!(benches);
