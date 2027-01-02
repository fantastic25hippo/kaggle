#pragma once

#include <string>

namespace t4x2 {

enum class TransportRegime {
    REGIME_A_GRAPHED_TP2_EP2 = 0, // p2p_matrix == true
    REGIME_B_PREFILL_TC     = 1, // prefill M > 8
    REGIME_C_SHM_SAFE_PP2   = 2, // p2p_matrix == false fallback
};

struct BootProbeCaps {
    bool p2p_matrix = false;
    int  gpu_count = 2;
    int  allreduce_per_block = 2;
    int  gdp_allreduce_per_block = 0;
    bool sm75_only = true;
};

struct TransportPlan {
    TransportRegime regime = TransportRegime::REGIME_C_SHM_SAFE_PP2;
    std::string mode;
    int  tp_degree = 1;
    int  ep_degree = 2;
    int  pp_degree = 2;
    bool use_p2p = false;
    bool use_shm_safe = true;
    bool graphed = false;
    bool prefill = false;
    std::string allreduce_transport;
    int  allreduce_per_block = 0;
    int  gdp_allreduce_per_block = 0;
    int  max_hidden_size_mib = 0;
    double max_handoff_ms = 0.0;
    bool grouped_dp4a_prefill = false;
    bool bf16_tc_allowed = false;
    bool bf16_allreduce_allowed = false;
    double fallback_floor_fraction_of_regime_a = 1.0;
};

class TransportSelector {
public:
    // Boot-probed selector; hard asserts <=2 AllReduces/block and 0 GDP AllReduces.
    static TransportPlan select(const BootProbeCaps & probe, bool prefill = false);
};

} // namespace t4x2
