#ifndef MLD_RIDGE_TEMPORAL_HPP
#define MLD_RIDGE_TEMPORAL_HPP

#include "hls_fixed_types.hpp"

constexpr int MLD_RIDGE_N_FLAT = 96;
constexpr int MLD_RIDGE_N_LAGS = 3; // t, t-5 (50ms), t-10 (100ms)
constexpr int MLD_RIDGE_RING_LEN = 11;
constexpr int MLD_RIDGE_N_LAGGED = MLD_RIDGE_N_FLAT * MLD_RIDGE_N_LAGS; // 288
constexpr int MLD_RIDGE_N_DOFS = 5;

void mld_ridge_temporal_infer(
    const hls_raw_t x_raw[MLD_RIDGE_N_FLAT],
    bool reset_state,
    hls_ridge_t y_angles[MLD_RIDGE_N_DOFS]
);

#endif // MLD_RIDGE_TEMPORAL_HPP