#include <cmath>
#include <iostream>
#include "mld_ridge_temporal.hpp"
#include "mld_ridge_golden.h"

int main() {
    hls_ridge_t y_pred[MLD_RIDGE_N_DOFS];
    double max_err = 0.0;

    std::cout << "=== C-Simulation: MLD Ridge-Temporal (ap_fixed<16,8>, "
              << GOLDEN_N_STEPS << " steps) ===\n";

    for (int t = 0; t < GOLDEN_N_STEPS; ++t) {
        mld_ridge_temporal_infer(GOLDEN_X_RAW[t], (t == 0), y_pred);
        for (int d = 0; d < MLD_RIDGE_N_DOFS; ++d) {
            double pred_f = static_cast<double>(y_pred[d]);
            double ref_f = static_cast<double>(GOLDEN_Y_REF[t][d]);
            double err = std::abs(pred_f - ref_f);
            if (err > max_err) {
                max_err = err;
            }
        }
    }

    std::cout << "Max absolute error across all steps/DoFs: " << max_err << " deg\n";
    if (max_err > 0.25) {
        std::cerr << "FAIL: erro acima de 0.25 deg!\n";
        return 1;
    }
    std::cout << "PASS: MLD Ridge-Temporal C-Simulation validada!\n";
    return 0;
}