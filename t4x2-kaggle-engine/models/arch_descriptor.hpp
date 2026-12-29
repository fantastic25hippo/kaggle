#pragma once

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace t4x2 {

// Residency classes are part of the model-agnostic runtime contract.
enum class ResidencyClass {
    TrunkResident,        // trunk / shared / latent / router / norms: 100% VRAM
    HotExpertPool,        // routed experts: hot VRAM slot banks
    ColdExpertStreamable, // routed experts ONLY: streamable from host RAM
    HostResidentEmbedding,// token_embd row-lookup only, never spilled from VRAM pool
    FinalTokenHead,       // lm_head, final token only
};

enum class TpRule {
    Mirror,        // full copy on every GPU
    SplitAxis0,    // shard along ne[0], quant-block aligned
    SplitAxis1,    // shard along ne[1], quant-block aligned
    SplitVocab,    // shard output vocabulary rows
    EpWholeExpert, // whole-expert EP ownership, expert stride = nb[2]
};

struct TensorSpec {
    std::string    name;          // GGUF tensor name pattern (layer 0 concrete or blk.N)
    std::vector<int64_t> ne;      // GGML dimensions [ne0, ne1, ne2, ...]
    std::string    quant;         // GGML quant type name
    ResidencyClass residency = ResidencyClass::TrunkResident;
    TpRule         tp        = TpRule::Mirror;
    bool           routed_expert  = false;
    bool           spillable      = false;
    bool           row_lookup_only = false;
};

struct ExpertTopology {
    int n_layer               = 0;
    int n_recurrent_layer     = 0;
    int n_sparse_attn_layer   = 0;
    int n_moe_layer           = 0;
    int n_dense_layer         = 0;
    int n_expert              = 0;
    int n_expert_used         = 0;
    int n_shared_expert       = 0;
};

struct TpEpRules {
    int tp_degree = 2;
    int ep_degree = 2;
    bool mirror_gdp_recurrent          = false;
    bool mirror_dsa_mqa_kv_indexer     = false;
    bool mirror_router_latent_norms_hc = false;
    int  allreduce_per_block     = 2;
    int  gdp_allreduce_per_block = 0;
    int  allreduce_total_per_token = 0; // fused ARs/tok derived from block schedule; 0 = not derived
    std::vector<std::string> mirrored_groups;
    std::vector<std::string> sharded_groups;
};

struct StateGeometry {
    int  kv_heads          = 0;
    int  head_dim_k        = 0;
    int  head_dim_v        = 0;
    int  dsa_top_k         = 0;
    int  conv_width        = 0;
    int  hc_streams        = 0;
    int64_t n_gdp_state_bytes = 0;
    int64_t n_kv_bytes_per_token = 0;
};

// Byte accounting source of truth for capacity planning. All *_gib fields are GiB.
struct MemorySizes {
    double trunk_sharded_gib           = 0.0; // 1x total across both GPUs (sharded TP=2)
    double trunk_mirrored_per_gpu_gib  = 0.0; // per-GPU copy; planner multiplies by 2
    double routed_experts_gib          = 0.0; // total routed experts over all layers
    double token_embedding_host_gib    = 0.0; // host-resident token_embd row lookup
    double runtime_fixed_gib           = 1.50; // total fixed runtime/KV/state/scratch
    double runtime_host_min_gib        = 1.50;
    double runtime_host_max_gib        = 2.00;
    double cap_budget_reserve_gib      = 0.0; // descriptor-provided reserve applied only under cap
    int64_t routed_offload_units       = 1;   // spill quantization units (layers or experts)
};

struct ArchDescriptor {
    std::string  arch;
    std::string  display_name;
    std::vector<std::string> required_kvs;
    std::vector<TensorSpec>  tensors;
    std::vector<std::string> block_schedule; // e.g. "gdp_recurrent", "dsa_sparse_moe"
    ExpertTopology  experts;
    TpEpRules       tp_ep;
    StateGeometry   state;
    MemorySizes     memory;

    bool validate(std::string * err = nullptr) const {
        auto fail = [&](const std::string & msg) {
            if (err != nullptr) {
                *err = msg;
            }
            return false;
        };
        if (arch.empty()) {
            return fail("arch descriptor missing arch name");
        }
        if (required_kvs.empty()) {
            return fail("arch descriptor missing required_kvs");
        }
        if (tensors.empty()) {
            return fail("arch descriptor missing tensor specs");
        }
        if (experts.n_layer <= 0 || experts.n_expert <= 0 || experts.n_expert_used <= 0) {
            return fail("arch descriptor invalid expert topology");
        }
        if (tp_ep.tp_degree < 1 || tp_ep.ep_degree < 1) {
            return fail("arch descriptor invalid TP/EP degree");
        }
        if (tp_ep.allreduce_per_block > 2) {
            return fail("arch descriptor exceeds <=2 AllReduces/block budget");
        }
        if (tp_ep.gdp_allreduce_per_block != 0) {
            return fail("arch descriptor GDP must have 0 AllReduces");
        }
        if (memory.trunk_sharded_gib < 0.0 || memory.trunk_mirrored_per_gpu_gib < 0.0 ||
                memory.routed_experts_gib < 0.0 || memory.runtime_fixed_gib <= 0.0) {
            return fail("arch descriptor invalid memory sizes");
        }
        if (memory.routed_offload_units <= 0) {
            return fail("arch descriptor invalid routed_offload_units");
        }
        for (const TensorSpec & t : tensors) {
            if (t.name.empty()) {
                return fail("arch descriptor tensor missing name");
            }
            if (t.routed_expert && t.residency != ResidencyClass::ColdExpertStreamable) {
                return fail("routed expert tensor must be ColdExpertStreamable: " + t.name);
            }
            if (!t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable) {
                return fail("non-routed tensor marked ColdExpertStreamable: " + t.name);
            }
            if (t.spillable && !(t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable)) {
                return fail("spill_set_violation: non-routed tensor marked spillable: " + t.name);
            }
            if (t.row_lookup_only &&
                    !(t.residency == ResidencyClass::HostResidentEmbedding || t.residency == ResidencyClass::TrunkResident)) {
                return fail("row_lookup_only tensor has invalid residency: " + t.name);
            }
        }
        return true;
    }

    void validate_or_throw() const {
        std::string err;
        if (!validate(&err)) {
            throw std::runtime_error("ArchDescriptor(" + arch + "): " + err);
        }
    }
};

} // namespace t4x2
