#include "qwen35moe_plugin.hpp"

namespace t4x2 {

ArchDescriptor make_qwen35moe_descriptor() {
    ArchDescriptor d;
    d.arch = "qwen35moe";
    d.display_name = "Qwen3.6-35B-A3B hybrid Gated DeltaNet + MoE";
    d.required_kvs = {
        "general.architecture",
        "general.file_type",
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.full_attention_interval",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.time_step_rank",
        "ssm.group_count",
        "rope.dimension_sections",
    };

    d.experts.n_layer = 40;
    d.experts.n_recurrent_layer = 30; // Gated DeltaNet layers (every layer except 4-full-attn interval)
    d.experts.n_sparse_attn_layer = 0;
    d.experts.n_moe_layer = 40;
    d.experts.n_dense_layer = 0;
    d.experts.n_expert = 256; // measured GGUF: 40 blocks, 256 experts, top-8
    d.experts.n_expert_used = 8;
    d.experts.n_shared_expert = 1;

    d.tp_ep.tp_degree = 2;
    d.tp_ep.ep_degree = 2;
    d.tp_ep.mirror_gdp_recurrent = false;
    d.tp_ep.mirror_dsa_mqa_kv_indexer = false;
    d.tp_ep.mirror_router_latent_norms_hc = true;
    d.tp_ep.allreduce_per_block = 2;
    d.tp_ep.gdp_allreduce_per_block = 0;
    d.tp_ep.mirrored_groups = {
        "attn_norm", "attn_post_norm", "ffn_norm", "ffn_gate_inp", "ffn_exp_probs_b",
        "ssm_a", "ssm_dt.bias", "ssm_norm",
    };
    d.tp_ep.sharded_groups = {
        "attn_qkv (GDN, head-aligned)", "attn_output", "attn_gate",
        "dense_ffn", "shared_experts",
    };

    d.state.kv_heads = 4;
    d.state.head_dim_k = 256;
    d.state.head_dim_v = 256;
    d.state.dsa_top_k = 0;
    d.state.conv_width = 4;
    d.state.hc_streams = 0;
    d.state.n_gdp_state_bytes = 30LL * 2 * 128 * 128 * 4;
    d.state.n_kv_bytes_per_token = 4 * 256 * 2 * 2;

    // Sizing ledger from DESIGN.md:
    // total weights 20.61 GiB; routed experts 18.374 GiB; trunk 2.236 GiB.
    // M0-8 measured 16/40 whole-block offload = 7.3496 GiB => 40.3% routed spill.
    d.memory.trunk_sharded_gib = 2.236;
    d.memory.trunk_mirrored_per_gpu_gib = 0.0;
    d.memory.routed_experts_gib = 18.374;
    d.memory.token_embedding_host_gib = 0.0;
    d.memory.runtime_fixed_gib = 1.50;
    d.memory.runtime_host_min_gib = 1.50;
    d.memory.runtime_host_max_gib = 2.00;
    d.memory.cap_budget_reserve_gib = 3.95;
    d.memory.routed_offload_units = 40; // whole MoE block granularity

    d.block_schedule.assign(40, "gdn_recurrent_moe");
    for (int il = 3; il < 40; il += 4) {
        d.block_schedule[il] = "full_attn_moe";
    }

    auto add = [&](const std::string & name, std::vector<int64_t> ne, const std::string & quant,
                   ResidencyClass rc, TpRule tp, bool routed = false, bool spillable = false,
                   bool row_lookup_only = false) {
        TensorSpec t;
        t.name = name;
        t.ne = std::move(ne);
        t.quant = quant;
        t.residency = rc;
        t.tp = tp;
        t.routed_expert = routed;
        t.spillable = spillable;
        t.row_lookup_only = row_lookup_only;
        d.tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {2048, 151936}, "Q4_K", ResidencyClass::TrunkResident, TpRule::Mirror,
        false, false, true);
    add("output_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("output.weight", {2048, 151936}, "Q6_K", ResidencyClass::FinalTokenHead, TpRule::SplitVocab);

    add("blk.0.attn_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.attn_post_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.attn_qkv.weight", {2048, 8192}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.0.attn_gate.weight", {2048, 2048}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.0.ssm_conv1d.weight", {4, 6144}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ssm_alpha.weight", {2048, 16}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ssm_beta.weight", {2048, 16}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ssm_a.weight", {16}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ssm_dt.bias", {16}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ssm_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.attn_output.weight", {2048, 2048}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis0);

    add("blk.3.attn_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.attn_q.weight", {2048, 4096}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.3.attn_k.weight", {2048, 512}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.3.attn_v.weight", {2048, 512}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.3.attn_output.weight", {4096, 2048}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis0);
    add("blk.3.attn_q_norm.weight", {256}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.attn_k_norm.weight", {256}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);

    add("blk.0.ffn_norm.weight", {2048}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ffn_gate_inp.weight", {2048, 256}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ffn_exp_probs_b.bias", {256}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ffn_gate_up_exps.weight", {2048, 1024, 256}, "Q4_K",
        ResidencyClass::ColdExpertStreamable, TpRule::EpWholeExpert, true, true);
    add("blk.0.ffn_down_exps.weight", {512, 2048, 256}, "Q4_K",
        ResidencyClass::ColdExpertStreamable, TpRule::EpWholeExpert, true, true);
    add("blk.0.ffn_gate_shexp.weight", {2048, 512}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.0.ffn_up_shexp.weight", {2048, 512}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.0.ffn_down_shexp.weight", {512, 2048}, "Q4_K", ResidencyClass::TrunkResident, TpRule::SplitAxis0);

    return d;
}

} // namespace t4x2
