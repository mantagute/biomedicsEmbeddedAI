#ifndef MLD_BFM_EXTRACT_HPP
#define MLD_BFM_EXTRACT_HPP

constexpr int MLD_WIN_SAMPLES = 308;
constexpr int MLD_N_CHANNELS = 128;
constexpr int MLD_WIN_TOTAL = MLD_WIN_SAMPLES * MLD_N_CHANNELS; // 39424
constexpr int MLD_N_BLOCKS = 32;                                // 16 EDC + 16 FDS (blocos 2x2)
constexpr int MLD_N_FEATURES = 96;                              // [Sigma(32) | Phi(32) | Omega(32)]
constexpr float MLD_FS_HZ = 2052.52f;

/**
 * @brief Núcleo reutilizável em silício: extrai `[Sigma | Phi | Omega]` (96 features)
 *        diretamente de uma janela bruta `(308, 128)` em layout row-major.
 */
void mld_bfm_extract_core(
    const float emg_window[MLD_WIN_TOTAL],
    float features_out[MLD_N_FEATURES]
);

/**
 * @brief Top-Level Vitis HLS standalone para benchmark/validação do extrator MLD-BFM.
 */
void mld_bfm_extract_top(
    const float* emg_window,
    float features_out[MLD_N_FEATURES]
);

#endif // MLD_BFM_EXTRACT_HPP