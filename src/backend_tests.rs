#[cfg(any(
    feature = "ref",
    feature = "avx",
    feature = "avx512",
    feature = "ifma",
    feature = "neon"
))]
use crate::ckks_block_backend_test_suite;

#[cfg(feature = "ref")]
ckks_block_backend_test_suite!(
    mod reference,
    backend = poulpy_cpu_portable::NTT4x30Portable,
    scalar = f64,
    encoder = poulpy_cpu_portable::ckks_encoding::EncodingFFTTable<f64>,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "avx")]
ckks_block_backend_test_suite!(
    mod avx,
    backend = poulpy_cpu_avx::NTT4x30Avx,
    scalar = f64,
    encoder = poulpy_cpu_avx::FFT64AvxEncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "avx512")]
ckks_block_backend_test_suite!(
    mod avx512,
    backend = poulpy_cpu_avx512::NTT4x30Avx512,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "ifma")]
ckks_block_backend_test_suite!(
    mod ifma,
    backend = poulpy_cpu_avx512::NTT3x42Ifma,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "ref")]
ckks_block_backend_test_suite!(
    mod reference_fft,
    backend = poulpy_cpu_portable::FFT64Portable,
    scalar = f64,
    encoder = poulpy_cpu_portable::ckks_encoding::EncodingFFTTable<f64>,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "avx")]
ckks_block_backend_test_suite!(
    mod avx_fft,
    backend = poulpy_cpu_avx::FFT64Avx,
    scalar = f64,
    encoder = poulpy_cpu_avx::FFT64AvxEncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "avx512")]
ckks_block_backend_test_suite!(
    mod avx512_fft,
    backend = poulpy_cpu_avx512::FFT64Avx512,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "avx-rayon")]
ckks_block_backend_test_suite!(
    mod avx_rayon,
    backend = poulpy_cpu_avx::NTT4x30AvxRayon,
    scalar = f64,
    encoder = poulpy_cpu_avx::FFT64AvxEncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "avx-rayon")]
ckks_block_backend_test_suite!(
    mod avx_fft_rayon,
    backend = poulpy_cpu_avx::FFT64AvxRayon,
    scalar = f64,
    encoder = poulpy_cpu_avx::FFT64AvxEncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "avx512-rayon")]
ckks_block_backend_test_suite!(
    mod avx512_rayon,
    backend = poulpy_cpu_avx512::NTT4x30Avx512Rayon,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "avx512-rayon")]
ckks_block_backend_test_suite!(
    mod avx512_fft_rayon,
    backend = poulpy_cpu_avx512::FFT64Avx512Rayon,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "ifma-rayon")]
ckks_block_backend_test_suite!(
    mod ifma_rayon,
    backend = poulpy_cpu_avx512::NTT3x42IfmaRayon,
    scalar = f64,
    encoder = poulpy_cpu_avx512::FFT64Avx512EncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "neon")]
ckks_block_backend_test_suite!(
    mod neon,
    backend = poulpy_cpu_arm::NTT4x30Neon,
    scalar = f64,
    encoder = poulpy_cpu_arm::FFT64NeonEncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "neon")]
ckks_block_backend_test_suite!(
    mod neon_fft,
    backend = poulpy_cpu_arm::FFT64Neon,
    scalar = f64,
    encoder = poulpy_cpu_arm::FFT64NeonEncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);

#[cfg(feature = "neon-rayon")]
ckks_block_backend_test_suite!(
    mod neon_rayon,
    backend = poulpy_cpu_arm::NTT4x30NeonRayon,
    scalar = f64,
    encoder = poulpy_cpu_arm::FFT64NeonEncodingTable,
    params = poulpy_ckks::test_suite::BASE52_PARAMS_F64,
);

#[cfg(feature = "neon-rayon")]
ckks_block_backend_test_suite!(
    mod neon_fft_rayon,
    backend = poulpy_cpu_arm::FFT64NeonRayon,
    scalar = f64,
    encoder = poulpy_cpu_arm::FFT64NeonEncodingTable,
    params = poulpy_ckks::test_suite::BASE19_PARAMS_F64,
);
