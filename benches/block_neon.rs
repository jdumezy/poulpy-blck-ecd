mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use poulpy_cpu_arm::{FFT64NeonEncodingTable, NTT4x30Neon};

fn blocks(c: &mut Criterion) {
    common::bench_blocks::<NTT4x30Neon, FFT64NeonEncodingTable>(c, "neon");
    #[cfg(feature = "neon-rayon")]
    common::bench_blocks::<poulpy_cpu_arm::NTT4x30NeonRayon, FFT64NeonEncodingTable>(
        c,
        "neon-rayon",
    );
}

criterion_group!(benches, blocks);
criterion_main!(benches);
