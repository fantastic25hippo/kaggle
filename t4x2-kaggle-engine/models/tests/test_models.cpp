#include "../registry.hpp"
#include "../../runtime/capacity_planner.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace t4x2;

namespace {
int failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

bool near(double a, double b, double tol = 0.05) {
    return std::fabs(a - b) <= tol;
}

const TensorSpec * find_tensor(const ArchDescriptor & d, const std::string & name) {
    for (const auto & t : d.tensors) {
        if (t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

void test_registry() {
    check(find_descriptor("qwen35moe") != nullptr, "qwen35moe plug-in registered");
    check(find_descriptor("nemochonk") != nullptr, "nemochonk plug-in registered");
    check(find_descriptor("unknown_arch") == nullptr, "unknown arch returns nullptr");
    check(builtin_model_plugins().size() == 2, "two built-in model plugins");
}

void test_qwen_descriptor() {
    const ArchDescriptor * dp = find_descriptor("qwen35moe");
    if (dp == nullptr) {
        return;
    }
    const ArchDescriptor & d = *dp;
    std::string err;
    check(d.validate(&err), "qwen35moe descriptor validates: " + err);
    check(d.arch == "qwen35moe", "qwen35moe arch string");
    check(d.tp_ep.tp_degree == 2 && d.tp_ep.ep_degree == 2, "qwen35moe TP=2 EP=2");
    check(d.tp_ep.allreduce_per_block <= 2 && d.tp_ep.gdp_allreduce_per_block == 0,
          "qwen35moe AllReduce budget");
    check(d.experts.n_layer == 40, "qwen35moe 40 blocks");
    check(d.experts.n_expert == 256 && d.experts.n_expert_used == 8,
          "qwen35moe measured 256 experts top-8");

    const TensorSpec * qkv = find_tensor(d, "blk.0.attn_qkv.weight");
    check(qkv != nullptr && qkv->residency == ResidencyClass::TrunkResident &&
              qkv->tp == TpRule::SplitAxis1 && !qkv->spillable,
          "qwen35moe GDN attn_qkv sharded TP=2, VRAM-resident");
    const TensorSpec * gate_up = find_tensor(d, "blk.0.ffn_gate_up_exps.weight");
    check(gate_up != nullptr && gate_up->routed_expert && gate_up->spillable &&
              gate_up->residency == ResidencyClass::ColdExpertStreamable &&
              gate_up->tp == TpRule::EpWholeExpert,
          "qwen35moe routed experts EP=2 streamable");
    const TensorSpec * router = find_tensor(d, "blk.0.ffn_gate_inp.weight");
    check(router != nullptr && router->tp == TpRule::Mirror && !router->spillable,
          "qwen35moe router mirrored, never spilled");
    const TensorSpec * embd = find_tensor(d, "token_embd.weight");
    check(embd != nullptr && !embd->spillable && embd->row_lookup_only,
          "qwen35moe token_embd never spilled");
}

void test_nemochonk_descriptor() {
    const ArchDescriptor * dp = find_descriptor("nemochonk");
    if (dp == nullptr) {
        return;
    }
    const ArchDescriptor & d = *dp;
    std::string err;
    check(d.validate(&err), "nemochonk descriptor validates: " + err);
    check(d.arch == "nemochonk", "nemochonk arch string");
    check(d.tp_ep.tp_degree == 2 && d.tp_ep.ep_degree == 2, "nemochonk TP=2 EP=2");
    check(d.tp_ep.mirror_gdp_recurrent && d.tp_ep.mirror_dsa_mqa_kv_indexer &&
              d.tp_ep.mirror_router_latent_norms_hc,
          "nemochonk mirror rules declared");
    check(d.tp_ep.allreduce_per_block <= 2 && d.tp_ep.gdp_allreduce_per_block == 0,
          "nemochonk <=2 AllReduce/block and 0 GDP AllReduce");
    check(d.experts.n_layer == 40 && d.experts.n_recurrent_layer == 32 &&
              d.experts.n_sparse_attn_layer == 8 && d.experts.n_expert == 512 &&
              d.experts.n_expert_used == 10,
          "nemochonk topology 40/32/8/512 top-10");
    check(d.state.dsa_top_k == 2048 && d.state.hc_streams == 3,
          "nemochonk DSA top-2048 and 3-way hyper-connections");
    check(d.state.conv_width == 4, "nemochonk GDP conv kernel 4");

    // GDP recurrent tensors mirrored
    for (const char * name : { "blk.2.attn_q.weight", "blk.2.attn_k.weight", "blk.2.attn_v.weight",
                               "blk.2.attn_output.weight", "blk.2.attn_gate.weight",
                               "blk.2.ssm_conv1d.weight", "blk.2.ssm_alpha.weight",
                               "blk.2.ssm_beta.weight", "blk.2.ssm_a.weight", "blk.2.ssm_dt.bias",
                               "blk.2.ssm_norm.weight", "cache_r_l2" }) {
        const TensorSpec * t = find_tensor(d, name);
        check(t != nullptr && t->tp == TpRule::Mirror && !t->spillable,
              std::string("nemochonk GDP tensor mirrored: ") + name);
    }

    // DSA MQA K/V + indexer mirrored, Q/O split
    const TensorSpec * dq = find_tensor(d, "blk.3.attn_q.weight");
    const TensorSpec * dk = find_tensor(d, "blk.3.attn_k.weight");
    const TensorSpec * dv = find_tensor(d, "blk.3.attn_v.weight");
    const TensorSpec * dout = find_tensor(d, "blk.3.attn_output.weight");
    const TensorSpec * idx = find_tensor(d, "blk.3.indexer.attn_q_b.weight");
    check(dq != nullptr && dq->tp == TpRule::SplitAxis1, "nemochonk DSA Q split");
    check(dout != nullptr && dout->tp == TpRule::SplitAxis0, "nemochonk DSA O split");
    check(dk != nullptr && dk->tp == TpRule::Mirror, "nemochonk DSA MQA K mirrored");
    check(dv != nullptr && dv->tp == TpRule::Mirror, "nemochonk DSA MQA V mirrored");
    check(idx != nullptr && idx->tp == TpRule::Mirror, "nemochonk DSA indexer mirrored");
    const TensorSpec * kcache = find_tensor(d, "cache_k_l3");
    check(kcache != nullptr && kcache->tp == TpRule::Mirror, "nemochonk DSA KV cache mirrored");

    // Routed experts streamable, shared/latent/router/hc mirrored or split appropriately
    const TensorSpec * up_exps = find_tensor(d, "blk.2.ffn_up_exps.weight");
    const TensorSpec * down_exps = find_tensor(d, "blk.2.ffn_down_exps.weight");
    check(up_exps != nullptr && up_exps->routed_expert && up_exps->spillable &&
              up_exps->residency == ResidencyClass::ColdExpertStreamable &&
              up_exps->tp == TpRule::EpWholeExpert && up_exps->ne.size() == 3 &&
              up_exps->ne[2] == 512,
          "nemochonk routed up_exps EP=2 with full 512 expert axis");
    check(down_exps != nullptr && down_exps->routed_expert && down_exps->spillable &&
              down_exps->tp == TpRule::EpWholeExpert,
          "nemochonk routed down_exps EP=2 streamable");
    const TensorSpec * router = find_tensor(d, "blk.2.ffn_gate_inp.weight");
    check(router != nullptr && router->tp == TpRule::Mirror && !router->spillable,
          "nemochonk router mirrored over global 512 experts");
    const TensorSpec * latent_up = find_tensor(d, "blk.2.ffn_latent_up.weight");
    check(latent_up != nullptr && latent_up->tp == TpRule::Mirror && !latent_up->spillable,
          "nemochonk latent projection mirrored, resident");
    const TensorSpec * hc = find_tensor(d, "blk.2.hc_attn_mix.weight");
    check(hc != nullptr && hc->tp == TpRule::Mirror && !hc->spillable,
          "nemochonk hyper-connection tensor mirrored");
    const TensorSpec * shexp = find_tensor(d, "blk.2.ffn_up_shexp.weight");
    check(shexp != nullptr && !shexp->spillable && shexp->tp == TpRule::SplitAxis1,
          "nemochonk shared expert dense tensor split TP=2, never spilled");

    const TensorSpec * embd = find_tensor(d, "token_embd.weight");
    check(embd != nullptr && embd->residency == ResidencyClass::HostResidentEmbedding &&
              embd->row_lookup_only && !embd->spillable && !embd->routed_expert,
          "nemochonk token_embd host row-lookup only");
    const TensorSpec * output = find_tensor(d, "output.weight");
    check(output != nullptr && output->tp == TpRule::SplitVocab && !output->spillable,
          "nemochonk lm_head vocab-split");
}

void test_four_cell_plans() {
    const ArchDescriptor * dq = find_descriptor("qwen35moe");
    const ArchDescriptor * dn = find_descriptor("nemochonk");
    if (dq == nullptr || dn == nullptr) {
        return;
    }

    CapacityConfig full;
    full.cap_vram_mib = 0;
    CapacityConfig cap;
    cap.cap_vram_mib = kCap20000Mib;

    // Cell 1: Qwen3.6 Full
    const CellPlan q_full = CapacityPlanner::plan(*dq, full);
    check(near(q_full.total_vram_gib, 22.11, 0.02), "Qwen3.6 Full budget 22.11 GiB");
    check(near(q_full.budget_vram_mib_per_gpu, 11320.0, 2.0), "Qwen3.6 Full 11,320 MiB/GPU");
    check(q_full.budget_vram_mib_per_gpu <= 13600.0, "Qwen3.6 Full <=13,600 MiB/GPU guard");
    check(near(q_full.spilled_routed_gib, 0.0, 1e-9), "Qwen3.6 Full zero spill");
    check(near(q_full.fixed_vram_gib, 1.50, 1e-9), "Qwen3.6 Full fixed 1.50 GiB");

    // Cell 2: Qwen3.6 20,000 MiB Cap
    const CellPlan q_cap = CapacityPlanner::plan(*dq, cap);
    check(q_cap.guard_mib_per_gpu == 9600, "Qwen3.6 Cap guard 9,600 MiB/GPU");
    check(near(q_cap.spilled_routed_gib, 7.35, 0.02), "Qwen3.6 Cap spill 7.35 GiB");
    check(near(q_cap.hot_routed_pct, 60.0, 0.2), "Qwen3.6 Cap 60% resident / 40% whole-block spill");
    check(near(100.0 - q_cap.hot_routed_pct, 40.0, 0.3), "Qwen3.6 Cap routed spill ~40%");
    check(near(q_cap.fixed_vram_gib + q_cap.trunk_vram_gib + q_cap.hot_routed_gib, 14.76, 0.02),
          "Qwen3.6 Cap total 14.76 GiB");
    check(near(q_cap.budget_vram_mib_per_gpu, 7557.0, 3.0), "Qwen3.6 Cap ~7,557 MiB/GPU");
    check(q_cap.budget_vram_mib_per_gpu <= 9600.0, "Qwen3.6 Cap <=9,600 MiB/GPU guard");
    check(near(q_cap.host_ram_min_gib, 9.85, 0.02) && near(q_cap.host_ram_max_gib, 10.85, 0.02),
          "Qwen3.6 Cap host RAM 9.85-10.85 GiB");
    check(near(q_cap.cgroup_headroom_min_gib, 19.15, 0.02) &&
              near(q_cap.cgroup_headroom_max_gib, 20.15, 0.02),
          "Qwen3.6 Cap cgroup headroom 19.15-20.15 GiB");
    check(!q_cap.cold_pool_tensors.empty(), "Qwen3.6 Cap cold pool populated with routed experts");

    // Cell 3: NemoChonk IQ2_S Full
    const CellPlan n_full = CapacityPlanner::plan(*dn, full);
    check(n_full.guard_mib_per_gpu == 13600, "NemoChonk Full guard 13,600 MiB/GPU");
    check(near(n_full.fixed_vram_gib, 1.50, 1e-9), "NemoChonk fixed runtime 1.50 GiB");
    check(near(n_full.trunk_vram_gib, 3.49, 0.01), "NemoChonk trunk VRAM 3.49 GiB (mirror duplication accounted)");
    check(near(n_full.fixed_vram_gib + n_full.trunk_vram_gib, 4.99, 0.01),
          "NemoChonk Full fixed 4.99 GiB");
    check(near(n_full.hot_routed_gib, 21.57, 0.02), "NemoChonk Full hot routed 21.57 GiB");
    check(near(n_full.hot_routed_pct, 77.4, 0.2), "NemoChonk Full 77.4% hot");
    check(near(n_full.spilled_routed_gib, 6.29, 0.02), "NemoChonk Full spill >=6.29 GiB");
    check(near(n_full.total_vram_gib, 26.56, 0.02), "NemoChonk Full total 26.56 GiB");
    check(n_full.budget_vram_mib_per_gpu <= 13600.0, "NemoChonk Full <=13,600 MiB/GPU guard");
    check(near(n_full.host_ram_min_gib, 10.29, 0.02) && near(n_full.host_ram_max_gib, 11.29, 0.02),
          "NemoChonk Full host RAM 10.29-11.29 GiB");
    check(near(n_full.cgroup_headroom_min_gib, 18.71, 0.02) &&
              near(n_full.cgroup_headroom_max_gib, 19.71, 0.02),
          "NemoChonk Full cgroup headroom 18.71-19.71 GiB");

    // Cell 4: NemoChonk IQ2_S 20,000 MiB Cap
    const CellPlan n_cap = CapacityPlanner::plan(*dn, cap);
    check(n_cap.guard_mib_per_gpu == 9600, "NemoChonk Cap guard 9,600 MiB/GPU");
    check(near(n_cap.hot_routed_gib, 13.76, 0.02), "NemoChonk Cap hot routed 13.76 GiB");
    check(near(n_cap.hot_routed_pct, 49.4, 0.2), "NemoChonk Cap 49.4% hot");
    check(near(n_cap.spilled_routed_gib, 14.10, 0.02), "NemoChonk Cap spill >=14.10 GiB");
    check(near(n_cap.total_vram_gib, 18.75, 0.02), "NemoChonk Cap total 18.75 GiB");
    check(n_cap.budget_vram_mib_per_gpu <= 9600.0, "NemoChonk Cap <=9,600 MiB/GPU guard");
    check(near(n_cap.host_ram_min_gib, 18.10, 0.02) && near(n_cap.host_ram_max_gib, 19.10, 0.02),
          "NemoChonk Cap host RAM 18.10-19.10 GiB");
    check(near(n_cap.cgroup_headroom_min_gib, 10.90, 0.02) &&
              near(n_cap.cgroup_headroom_max_gib, 11.90, 0.02),
          "NemoChonk Cap cgroup headroom 10.90-11.90 GiB");

    for (const CellPlan * p : { &q_cap, &n_full, &n_cap }) {
        for (const std::string & name : p->cold_pool_tensors) {
            check(name.find("_exps.weight") != std::string::npos,
                  "cold pool contains routed experts only: " + name);
        }
    }

    // Spill-set rejection: corrupt nemochonk token_embd to spillable -> planner aborts.
    ArchDescriptor bad = *dn;
    for (TensorSpec & t : bad.tensors) {
        if (t.name == "token_embd.weight") {
            t.residency = ResidencyClass::ColdExpertStreamable;
            t.spillable = true;
        }
    }
    bool threw = false;
    try {
        CapacityPlanner::plan(bad, cap);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "non-routed spill aborts planner");

    // Invalid cap rejected.
    CapacityConfig bad_cap;
    bad_cap.cap_vram_mib = 5000;
    threw = false;
    try {
        CapacityPlanner::plan(*dq, bad_cap);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "invalid --cap-vram-mib rejected");
}

} // namespace

int main() {
    test_registry();
    test_qwen_descriptor();
    test_nemochonk_descriptor();
    test_four_cell_plans();
    if (failures != 0) {
        std::cerr << failures << " model test failure(s)\n";
        return 1;
    }
    std::cout << "test_models: PASS\n";
    return 0;
}
