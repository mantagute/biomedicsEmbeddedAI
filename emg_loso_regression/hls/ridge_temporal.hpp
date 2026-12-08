#ifndef RIDGE_TEMPORAL_HPP
#define RIDGE_TEMPORAL_HPP

#include "hls_fixed_types.hpp"

constexpr int RIDGE_N_FLAT = 384;
constexpr int RIDGE_N_LAGS = 3;   // t, t-5 (50ms), t-10 (100ms)
constexpr int RIDGE_RING_LEN = 11;
constexpr int RIDGE_N_LAGGED = RIDGE_N_FLAT * RIDGE_N_LAGS; // 1152
constexpr int RIDGE_N_DOFS = 5;

void ridge_temporal_infer(
    const hls_raw_t x_raw[RIDGE_N_FLAT],
    bool reset_state,
    hls_ridge_t y_angles[RIDGE_N_DOFS]
);

#endif // RIDGE_TEMPORAL_HPP
