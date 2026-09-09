mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_arm::{FFT64NeonReimTable, NTT4x30Neon};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT4x30Neon, FFT64NeonReimTable>(c, "neon");
    #[cfg(feature = "neon-rayon")]
    common::bench_blocks::<poulpy_cpu_arm::NTT4x30NeonRayon, FFT64NeonReimTable>(c, "neon-rayon");
}

criterion_group!(benches, blocks);
criterion_main!(benches);
