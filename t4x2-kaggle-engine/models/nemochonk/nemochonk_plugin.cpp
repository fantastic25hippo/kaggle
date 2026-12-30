#include "nemochonk_plugin.hpp"

namespace t4x2 {

ArchDescriptor make_nemochonk_descriptor() {
    ArchDescriptor d;
    d.arch = "nemochonk";
    d.display_name = "Nemotron-style hybrid GDP recurrent + DSA sparse attention + latent MoE";
    d.required_kvs = {
        "general.architecture",
        "general.file_type",
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "ssm.conv_kernel",
        "ssm.inner_size",
        "ssm.state_size",
        "ssm.time_step_rank",
        "ssm.group_count",
        "hyper_connection_count",
        "expert_count",
        "expert_used_count",
        "expert_shared_count",
        "expert_feed_forward_length",
        "expert_latent_size",
        "vocab_size",
    };

    d.experts.n_layer = 40;
    d.experts.n_recurrent_layer = 32; // GDP blocks (head_count_kv == 0)
    d.experts.n_sparse_attn_layer = 8; // DSA blocks: 3,7,12,17,22,27,32,36 (all latent-MoE)
    // Reconciled against the measured GGUF header (1,048 tensors; oracle
    // header_tensor_count) and llama.cpp load_arch_tensors templates in
    // src/models/nemochonk.cpp: 4 globals + 4 dense-GDP x21 + 8 attn-only-GDP
    // x15 + 28 MoE x30 = 1,048. MoE = 20 GDP + 8 DSA; the 8 attn-only GDP
    // blocks (2,6,11,16,21,26,31,35) carry no FFN (expert_feed_forward_length
    // and feed_forward_length are both 0 there in the measured header KV).
    d.experts.n_moe_layer = 28;
    d.experts.n_dense_layer = 4; // blocks 0,1,38,39
    d.experts.n_expert = 512;
    d.experts.n_expert_used = 10; // measured GGUF: 40 blocks, 512 experts, top-10
    d.experts.n_shared_expert = 1;

    d.tp_ep.tp_degree = 2;
    d.tp_ep.ep_degree = 2;
    d.tp_ep.mirror_gdp_recurrent = true;
    d.tp_ep.mirror_dsa_mqa_kv_indexer = true;
    d.tp_ep.mirror_router_latent_norms_hc = true;
    // allreduce_per_block / allreduce_total_per_token are derived from the
    // block schedule below (not a legacy stub): GDP attn 0 AR, DSA attn 1 AR,
    // each FFN block (4 dense + 28 MoE) 1 fused AR. Max is 2 on DSA+MoE blocks.
    d.tp_ep.gdp_allreduce_per_block = 0;
    d.tp_ep.mirrored_groups = {
        "gdp_recurrent (wq/wk/wv/wo/wg/ssm_conv1d/ssm_alpha/ssm_beta/ssm_a/ssm_dt/ssm_norm + recurrent states)",
        "dsa_mqa_kv_indexer (attn_k/attn_v/cache_k/cache_v/cache_idx_*/indexer.*)",
        "router_latent_norms_hc (router/exp_probs_b/latent/attn_norm/ffn_*_norm/hc_*)",
    };
    d.tp_ep.sharded_groups = {
        "dsa_q (per-Q-head aligned)",
        "dsa_output (per-Q-head aligned)",
        "dense_ffn (FFN dim, block aligned)",
        "shared_experts (ffn_up_shexp/ffn_down_shexp)",
        "lm_head (output.weight vocab-split)",
    };

    d.state.kv_heads = 1;
    d.state.head_dim_k = 256;
    d.state.head_dim_v = 256;
    d.state.dsa_top_k = 2048;
    d.state.conv_width = 4;
    d.state.hc_streams = 3;
    d.state.n_gdp_state_bytes = 32LL * 24 * 128 * 128 * 4;
    // 8 DSA layers x (K+V: 1 head x 256 dims x 2 B x 2) = 8192 B, plus DSA
    // indexer K cache 8 x (128 dims x 2 B) = 2048 B => 10240 B/token.
    d.state.n_kv_bytes_per_token = 10240;

    // Sizing ledger from DESIGN.md:
    // Mirrored trunk 1.15 GiB x 2 + sharded trunk 1.19 GiB = 3.49 GiB; runtime fixed 1.50 GiB
    // => fixed 4.99 GiB. Routed experts 27.86 GiB. Token embedding host-resident 1.50 GiB.
    d.memory.trunk_sharded_gib = 1.19;
    d.memory.trunk_mirrored_per_gpu_gib = 1.15;
    d.memory.routed_experts_gib = 27.86;
    d.memory.token_embedding_host_gib = 1.50;
    d.memory.runtime_fixed_gib = 1.50;
    d.memory.runtime_host_min_gib = 1.50;
    d.memory.runtime_host_max_gib = 2.00;
    d.memory.cap_budget_reserve_gib = 0.0;
    d.memory.routed_offload_units = 28LL * 512; // per-expert granularity across 28 MoE blocks

    d.block_schedule.assign(40, "gdp_recurrent");
    for (int il : { 3, 7, 12, 17, 22, 27, 32, 36 }) {
        d.block_schedule[il] = "dsa_sparse_attn";
    }
    for (int il : { 0, 1, 38, 39 }) {
        d.block_schedule[il] += "_dense_ffn";
    }
    // Attn-only GDP blocks carry no FFN at all (measured header: both
    // feed_forward_length and expert_feed_forward_length are 0 there).
    const std::vector<int> attn_only_gdp = { 2, 6, 11, 16, 21, 26, 31, 35 };
    auto is_attn_only_gdp = [&](int il) {
        for (int x : attn_only_gdp) if (x == il) return true;
        return false;
    };
    for (int il = 0; il < 40; ++il) {
        if (il == 0 || il == 1 || il == 38 || il == 39 || is_attn_only_gdp(il)) {
            continue;
        }
        d.block_schedule[il] += "_latent_moe";
    }

    // Derive AllReduce counts from the schedule: DSA attn contributes 1 AR,
    // every FFN block (dense or latent-MoE, routed+shared fused) contributes
    // 1 AR, GDP recurrent attn contributes 0. Total fused ARs/token:
    // 8 DSA + 32 FFN (4 dense + 28 MoE) = 40; max per block = 2 (DSA+MoE).
    {
        int total_ar = 0;
        int max_per_block = 0;
        for (const std::string & blk : d.block_schedule) {
            int ar = 0;
            if (blk.rfind("dsa_sparse_attn", 0) == 0) ar += 1;
            if (blk.find("_dense_ffn") != std::string::npos ||
                blk.find("_latent_moe") != std::string::npos) ar += 1;
            total_ar += ar;
            if (ar > max_per_block) max_per_block = ar;
        }
        d.tp_ep.allreduce_per_block = max_per_block;
        d.tp_ep.allreduce_total_per_token = total_ar;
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

    // Embeddings / head / global
    add("token_embd.weight", {3072, 262144}, "BF16", ResidencyClass::HostResidentEmbedding,
        TpRule::Mirror, false, false, true);
    add("output.weight", {3072, 262144}, "IQ4_XS", ResidencyClass::FinalTokenHead, TpRule::SplitVocab);
    add("output_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("hc_head_read.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);

    // GDP recurrent block (mirrored: zero GDP AllReduces)
    add("blk.2.attn_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_attn_read.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_attn_write.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_attn_mix.weight", {3, 3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_moe_read.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.attn_q.weight", {3072, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.attn_k.weight", {3072, 9216}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.attn_v.weight", {3072, 4608}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.attn_output.weight", {1536, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.attn_gate.weight", {3072, 1536}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_conv1d.weight", {4, 18528}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_alpha.weight", {3072, 24}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_beta.weight", {3072, 72}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_a.weight", {24}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_dt.bias", {24}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ssm_norm.weight", {1536}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("cache_r_l2", {18528 * 3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);

    // DSA sparse attention block (MQA K/V + indexer mirrored, Q/O split)
    add("blk.3.attn_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.attn_q.weight", {3072, 4096}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.3.attn_k.weight", {3072, 256}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.attn_v.weight", {3072, 256}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.attn_output.weight", {4096, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis0);
    add("blk.3.indexer.attn_q_b.weight", {3072, 512}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.attn_k.weight", {3072, 128}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.k_norm.weight", {128}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.k_norm.bias", {128}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.q_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.q_norm.bias", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.3.indexer.proj.weight", {3072, 4}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("cache_k_l3", {256, 4096}, "F16", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("cache_v_l3", {256, 4096}, "F16", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("cache_idx_k_l3", {128, 4096}, "F16", ResidencyClass::TrunkResident, TpRule::Mirror);

    // Dense FFN block 0 (split FFN dim)
    add("blk.0.ffn_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.0.ffn_up.weight", {3072, 4096}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.0.ffn_down.weight", {4096, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis0);

    // Latent MoE block 2 (routed experts streamable ONLY; all else VRAM-resident/mirrored)
    add("blk.2.ffn_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_pre_exp_norm.weight", {3072}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_routed_norm.weight", {768}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_gate_inp.weight", {3072, 512}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_exp_probs_b.bias", {512}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_latent_down.weight", {3072, 768}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_latent_up.weight", {768, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.ffn_up_exps.weight", {768, 4096, 512}, "IQ2_S",
        ResidencyClass::ColdExpertStreamable, TpRule::SplitAxis1, true, true);
    add("blk.2.ffn_down_exps.weight", {4096, 768, 512}, "IQ2_S",
        ResidencyClass::ColdExpertStreamable, TpRule::SplitAxis0, true, true);
    add("blk.2.ffn_up_shexp.weight", {3072, 4096}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis1);
    add("blk.2.ffn_down_shexp.weight", {4096, 3072}, "IQ2_S", ResidencyClass::TrunkResident, TpRule::SplitAxis0);
    add("blk.2.hc_ffn_read.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_ffn_write.weight", {3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);
    add("blk.2.hc_ffn_mix.weight", {3, 3}, "F32", ResidencyClass::TrunkResident, TpRule::Mirror);

    return d;
}

} // namespace t4x2
