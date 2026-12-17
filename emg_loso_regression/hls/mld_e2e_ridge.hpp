#ifndef MLD_E2E_RIDGE_HPP
#define MLD_E2E_RIDGE_HPP

#include "hls_fixed_types.hpp"
#include "mld_bfm_extract.hpp"
#include "mld_ridge_temporal.hpp"

void mld_e2e_ridge_infer(
    const float* emg_window,
    bool reset_state,
    hls_ridge_t y_angles[MLD_RIDGE_N_DOFS]
);

#endif // MLD_E2E_RIDGE_HPP
