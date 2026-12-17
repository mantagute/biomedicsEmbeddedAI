#include <cmath>
#include <iostream>
#include "mld_bfm_extract.hpp"

int main() {
    static float emg[MLD_WIN_TOTAL];
    for (int i = 0; i < MLD_WIN_TOTAL; ++i) {
        emg[i] = 0.0f;
    }

    constexpr float kTwoPi = 6.2831853071795864769f;

    // Bloco 0 (EDC canais 0, 1, 8, 9): senoide pura 80 Hz sincronizada -> Phi ~ 80 Hz, Omega = 1.0
    const int b0_ch[4] = {0, 1, 8, 9};
    for (int t = 0; t < MLD_WIN_SAMPLES; ++t) {
        const float v = std::sin(kTwoPi * 80.0f * static_cast<float>(t) / MLD_FS_HZ);
        for (int k = 0; k < 4; ++k) {
            emg[t * MLD_N_CHANNELS + b0_ch[k]] = v;
        }
    }

    // Bloco 16 (FDS canais 64, 65, 72, 73): 4 modos ortogonais de mesma energia -> Omega ~ 4.0
    const int b16_ch[4] = {64, 65, 72, 73};
    for (int t = 0; t < MLD_WIN_SAMPLES; ++t) {
        for (int k = 0; k < 4; ++k) {
            const float freq_k = static_cast<float>(k + 1);
            emg[t * MLD_N_CHANNELS + b16_ch[k]] =
                std::sin(kTwoPi * freq_k * static_cast<float>(t) / static_cast<float>(MLD_WIN_SAMPLES));
        }
    }

    float feats[MLD_N_FEATURES];
    mld_bfm_extract_top(emg, feats);

    const float sig0 = feats[0];
    const float phi0 = feats[MLD_N_BLOCKS + 0];
    const float omg0 = feats[2 * MLD_N_BLOCKS + 0];
    const float omg16 = feats[2 * MLD_N_BLOCKS + 16];
    const float sig1 = feats[1];
    const float omg1 = feats[2 * MLD_N_BLOCKS + 1];

    std::cout << "=== C-Simulation: MLD-BFM 96 Hardware Extractor (Jacobi 4x4) ===\n";
    std::cout << "Bloco 0  (80 Hz rank-1) : Sigma=" << sig0 << " | Phi=" << phi0 << " Hz | Omega=" << omg0 << "\n";
    std::cout << "Bloco 16 (4 ortogonais) : Omega=" << omg16 << "\n";
    std::cout << "Bloco 1  (silencioso)   : Sigma=" << sig1 << " | Omega=" << omg1 << "\n";

    bool ok = true;
    if (std::fabs(sig0 - 0.7071f) > 0.02f) ok = false;
    if (std::fabs(phi0 - 80.0f) > 1.5f) ok = false;
    if (std::fabs(omg0 - 1.0f) > 1e-3f) ok = false;
    if (std::fabs(omg16 - 4.0f) > 1e-2f) ok = false;
    if (std::fabs(sig1) > 1e-6f || std::fabs(omg1 - 1.0f) > 1e-5f) ok = false;

    if (!ok) {
        std::cerr << "FAIL: invariante fisica violada no extrator HLS!\n";
        return 1;
    }
    std::cout << "PASS: MLD-BFM 96 Hardware Extractor validado!\n";
    return 0;
}