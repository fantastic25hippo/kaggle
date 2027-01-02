#include "transport.hpp"

#include <stdexcept>

namespace t4x2 {

TransportPlan TransportSelector::select(const BootProbeCaps & probe, bool prefill) {
    if (probe.gpu_count != 2) {
        throw std::invalid_argument("TransportSelector: expected exactly 2 GPUs");
    }
    if (probe.allreduce_per_block > 2) {
        throw std::runtime_error("tp_ep_allreduce_budget_check: >2 AllReduces/block");
    }
    if (probe.gdp_allreduce_per_block != 0) {
        throw std::runtime_error("tp_ep_allreduce_budget_check: GDP must have 0 AllReduces");
    }

    TransportPlan p;
    p.prefill = prefill;
    p.allreduce_per_block = probe.allreduce_per_block;
    p.gdp_allreduce_per_block = probe.gdp_allreduce_per_block;
    p.grouped_dp4a_prefill = false;    // HARD BAN in v0
    p.bf16_tc_allowed = false;         // HARD BAN on sm_75
    p.bf16_allreduce_allowed = false;  // HARD BAN on sm_75 (cc < 80; force FP16/FP32 collectives)

    if (probe.p2p_matrix) {
        p.use_p2p = true;
        p.use_shm_safe = false;
        p.ep_degree = 2;
        p.tp_degree = 2;
        p.pp_degree = 1;
        p.allreduce_transport = "megatron_tp2_p2p";
        p.max_handoff_ms = 0.012; // <=12 us P2P AllReduce budget
        if (prefill) {
            p.regime = TransportRegime::REGIME_B_PREFILL_TC;
            p.mode = "regime_b_prefill_tc_tp2_ep2";
            p.graphed = false; // FP16 TC hmma prefill, FP32 accum
            p.fallback_floor_fraction_of_regime_a = 1.0;
        } else {
            p.regime = TransportRegime::REGIME_A_GRAPHED_TP2_EP2;
            p.mode = "regime_a_graphed_megatron_tp2_ep2";
            p.graphed = true;
            p.fallback_floor_fraction_of_regime_a = 1.0;
        }
    } else {
        p.use_p2p = false;
        p.use_shm_safe = true;
        p.tp_degree = 1;
        p.ep_degree = 2; // per-GPU EP expert pools
        p.pp_degree = 2; // coarse 2-stage PP fallback
        p.allreduce_transport = "shm_safe_coarse_pp2";
        p.max_hidden_size_mib = 256;
        p.max_handoff_ms = 27.18; // measured 16-256 MiB handoffs 1.73-27.18 ms
        p.graphed = false;
        p.fallback_floor_fraction_of_regime_a = 0.50; // >=50% of Regime A tg floor
        if (prefill) {
            p.regime = TransportRegime::REGIME_B_PREFILL_TC;
            p.mode = "regime_b_prefill_tc_shm_safe_pp2";
        } else {
            p.regime = TransportRegime::REGIME_C_SHM_SAFE_PP2;
            p.mode = "regime_c_shm_safe_coarse_pp2";
        }
    }
    return p;
}

} // namespace t4x2
