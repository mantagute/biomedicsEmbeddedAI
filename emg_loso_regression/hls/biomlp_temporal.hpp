#ifndef BIOMLP_TEMPORAL_HPP
#define BIOMLP_TEMPORAL_HPP

#include "hls_fixed_types.hpp"

constexpr int BIO_N_FLAT = 384;
constexpr int BIO_N_MUSCLE_FEAT = 192;
constexpr int BIO_N_LAGS = 3;      // t, t-5 (50ms), t-10 (100ms)
constexpr int BIO_RING_LEN = 11;
constexpr int BIO_BRANCH_IN = BIO_N_MUSCLE_FEAT * BIO_N_LAGS; // 576
constexpr int BIO_BRANCH_UNITS = 24;
constexpr int BIO_FUSION_IN = BIO_BRANCH_UNITS * 2;           // 48
constexpr int BIO_FUSION_UNITS = 64;
constexpr int BIO_N_DOFS = 5;

void biomlp_temporal_infer(
    const hls_raw_t x_raw[BIO_N_FLAT],
    bool reset_state,
    hls_bio_t y_angles[BIO_N_DOFS]
);

#endif // BIOMLP_TEMPORAL_HPP
