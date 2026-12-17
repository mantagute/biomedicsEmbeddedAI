#ifndef MLD_BIOMLP_TEMPORAL_HPP
#define MLD_BIOMLP_TEMPORAL_HPP

#include "hls_fixed_types.hpp"

constexpr int MLD_BIO_N_FLAT = 96;
constexpr int MLD_BIO_N_MUSCLE_FEAT = 48;
constexpr int MLD_BIO_UNITS_PER_MUSCLE = 16; // 16 blocos 2x2 por grade 8x8
constexpr int MLD_BIO_N_LAGS = 3;            // t, t-5 (50ms), t-10 (100ms)
constexpr int MLD_BIO_RING_LEN = 11;
constexpr int MLD_BIO_BRANCH_IN = MLD_BIO_N_MUSCLE_FEAT * MLD_BIO_N_LAGS; // 144
constexpr int MLD_BIO_BRANCH_UNITS = 24;
constexpr int MLD_BIO_FUSION_IN = MLD_BIO_BRANCH_UNITS * 2;               // 48
constexpr int MLD_BIO_FUSION_UNITS = 64;
constexpr int MLD_BIO_N_DOFS = 5;

void mld_biomlp_temporal_infer(
    const hls_raw_t x_raw[MLD_BIO_N_FLAT],
    bool reset_state,
    hls_bio_t y_angles[MLD_BIO_N_DOFS]
);

#endif // MLD_BIOMLP_TEMPORAL_HPP