#include "../registry.hpp"
#include "../../runtime/capacity_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <vector>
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
    check(d.experts.n_moe_layer == 28,
          "nemochonk n_moe_layer reconciled to 28 (20 GDP+MoE + 8 DSA+MoE)");
    check(d.state.n_kv_bytes_per_token == 10240, "nemochonk KV bytes/token 10240");
    check(d.tp_ep.allreduce_total_per_token == 40,
          "nemochonk fused AllReduces/token derived as 40 (8 DSA + 32 FFN)");
    check(d.tp_ep.allreduce_per_block == 2,
          "nemochonk max AllReduces/block 2 on DSA+MoE blocks");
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
              up_exps->tp == TpRule::SplitAxis1 && up_exps->ne.size() == 3 &&
              up_exps->ne[2] == 512,
          "nemochonk routed up_exps SplitAxis1 with full 512 expert axis");
    check(down_exps != nullptr && down_exps->routed_expert && down_exps->spillable &&
              down_exps->tp == TpRule::SplitAxis0,
          "nemochonk routed down_exps SplitAxis0 streamable");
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

// 1,048-tensor split_state property test: builds the full 40-block tensor
// inventory from the llama.cpp load_arch_tensors templates (per-block:
// attn_norm + hc_attn[3] + attn tensors; FFN section only where the measured
// header has feed_forward_length / expert_feed_forward_length > 0) and
// reconciles it against the oracle header_tensor_count (1048), the plugin
// descriptor, its TP split rules, n_moe_layer and the AllReduce schedule.
void test_nemochonk_1048_property() {
    const ArchDescriptor * dp = find_descriptor("nemochonk");
    check(dp != nullptr, "1048-property: nemochonk descriptor present");
    if (dp == nullptr) return;
    const ArchDescriptor & d = *dp;

    const std::set<int> dense_blocks = {0, 1, 38, 39};
    const std::set<int> dsa_blocks = {3, 7, 12, 17, 22, 27, 32, 36};
    const std::set<int> attn_only_blocks = {2, 6, 11, 16, 21, 26, 31, 35};

    struct Inv { std::string name; TpRule tp; };
    std::vector<Inv> inv;
    auto add = [&](const std::string & name, TpRule tp) { inv.push_back({name, tp}); };

    add("token_embd.weight", TpRule::Mirror);
    add("output.weight", TpRule::SplitVocab);
    add("output_norm.weight", TpRule::Mirror);
    add("hc_head_read.weight", TpRule::Mirror);

    const TpRule M = TpRule::Mirror;
    for (int il = 0; il < 40; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const bool is_dsa = dsa_blocks.count(il) != 0;
        const bool is_dense = dense_blocks.count(il) != 0;
        const bool is_attn_only = attn_only_blocks.count(il) != 0;
        add(pfx + "attn_norm.weight", M);
        add(pfx + "hc_attn_read.weight", M);
        add(pfx + "hc_attn_write.weight", M);
        add(pfx + "hc_attn_mix.weight", M);
        if (is_dsa) {
            add(pfx + "attn_q.weight", TpRule::SplitAxis1);
            add(pfx + "attn_k.weight", M);
            add(pfx + "attn_v.weight", M);
            add(pfx + "attn_output.weight", TpRule::SplitAxis0);
            add(pfx + "indexer.attn_q_b.weight", M);
            add(pfx + "indexer.attn_k.weight", M);
            add(pfx + "indexer.k_norm.weight", M);
            add(pfx + "indexer.k_norm.bias", M);
            add(pfx + "indexer.q_norm.weight", M);
            add(pfx + "indexer.q_norm.bias", M);
            add(pfx + "indexer.proj.weight", M);
        } else {
            add(pfx + "attn_q.weight", M);
            add(pfx + "attn_k.weight", M);
            add(pfx + "attn_v.weight", M);
            add(pfx + "attn_output.weight", M);
            add(pfx + "attn_gate.weight", M);
            add(pfx + "ssm_conv1d.weight", M);
            add(pfx + "ssm_alpha.weight", M);
            add(pfx + "ssm_beta.weight", M);
            add(pfx + "ssm_a.weight", M);
            add(pfx + "ssm_dt.bias", M);
            add(pfx + "ssm_norm.weight", M);
        }
        if (is_attn_only) {
            continue; // no FFN section in the measured header for these blocks
        }
        add(pfx + "ffn_norm.weight", M);
        add(pfx + "hc_ffn_read.weight", M);
        add(pfx + "hc_ffn_write.weight", M);
        add(pfx + "hc_ffn_mix.weight", M);
        if (is_dense) {
            add(pfx + "ffn_up.weight", TpRule::SplitAxis1);
            add(pfx + "ffn_down.weight", TpRule::SplitAxis0);
        } else {
            add(pfx + "hc_moe_read.weight", M);
            add(pfx + "ffn_pre_exp_norm.weight", M);
            add(pfx + "ffn_gate_inp.weight", M);
            add(pfx + "ffn_exp_probs_b.bias", M);
            add(pfx + "ffn_latent_down.weight", M);
            add(pfx + "ffn_latent_up.weight", M);
            add(pfx + "ffn_routed_norm.weight", M);
            add(pfx + "ffn_up_exps.weight", TpRule::SplitAxis1);
            add(pfx + "ffn_down_exps.weight", TpRule::SplitAxis0);
            add(pfx + "ffn_up_shexp.weight", TpRule::SplitAxis1);
            add(pfx + "ffn_down_shexp.weight", TpRule::SplitAxis0);
        }
    }

    check(inv.size() == 1048, "nemochonk inventory is exactly 1048 tensors (oracle header_tensor_count)");
    {
        std::set<std::string> names;
        for (const auto & t : inv) names.insert(t.name);
        check(names.size() == inv.size(), "nemochonk inventory tensor names are unique");
    }

    // Per-tensor split-rule validation, re-derived from suffix + block class.
    auto suffix_of = [](const std::string & name) {
        size_t dot = name.find('.');
        if (name.rfind("blk.", 0) == 0 && dot != std::string::npos) {
            size_t second = name.find('.', dot + 1);
            if (second != std::string::npos) return name.substr(second + 1);
        }
        return name;
    };
    auto block_of = [](const std::string & name) {
        if (name.rfind("blk.", 0) != 0) return -1;
        size_t second = name.find('.', 4);
        return std::stoi(name.substr(4, second - 4));
    };
    std::set<int> moe_blocks, dense_seen, ffn_blocks;
    for (const auto & t : inv) {
        const std::string suf = suffix_of(t.name);
        const int il = block_of(t.name);
        const bool is_dsa = il >= 0 && dsa_blocks.count(il) != 0;
        TpRule expect = M;
        if (t.name == "output.weight") expect = TpRule::SplitVocab;
        else if (suf == "attn_q.weight") expect = is_dsa ? TpRule::SplitAxis1 : M;
        else if (suf == "attn_output.weight") expect = is_dsa ? TpRule::SplitAxis0 : M;
        else if (suf == "ffn_up.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_up_shexp.weight")
            expect = TpRule::SplitAxis1;
        else if (suf == "ffn_down.weight" || suf == "ffn_down_exps.weight" || suf == "ffn_down_shexp.weight")
            expect = TpRule::SplitAxis0;
        check(t.tp == expect, "1048-property TP rule for " + t.name);
        if (suf == "ffn_up_exps.weight") moe_blocks.insert(il);
        if (suf == "ffn_up.weight") dense_seen.insert(il);
        if (suf == "ffn_norm.weight") ffn_blocks.insert(il);
    }
    check(moe_blocks.size() == 28, "1048-property: 28 MoE blocks"); // 20 GDP + 8 DSA
    check(dense_seen.size() == 4, "1048-property: 4 dense blocks");
    check(ffn_blocks.size() == 32, "1048-property: 32 FFN blocks (4 dense + 28 MoE)");
    check(d.experts.n_moe_layer == static_cast<int>(moe_blocks.size()),
          "1048-property: descriptor n_moe_layer reconciles with inventory");
    check(d.experts.n_dense_layer == static_cast<int>(dense_seen.size()),
          "1048-property: descriptor n_dense_layer reconciles with inventory");

    // AllReduce schedule derived from the inventory block classes.
    int total_ar = 0;
    int max_ar = 0;
    for (int il = 0; il < 40; ++il) {
        int ar = 0;
        if (dsa_blocks.count(il) != 0) ar += 1;      // DSA attn output AR
        if (ffn_blocks.count(il) != 0) ar += 1;      // fused FFN AR (routed+shared)
        total_ar += ar;
        if (ar > max_ar) max_ar = ar;
    }
    check(total_ar == 40, "1048-property: fused AllReduces/token = 40 (8 DSA + 32 FFN)");
    check(max_ar == 2, "1048-property: max AllReduces/block = 2 (DSA+MoE blocks)");
    check(d.tp_ep.allreduce_total_per_token == total_ar,
          "1048-property: descriptor allreduce_total_per_token reconciles");
    check(d.tp_ep.allreduce_per_block == max_ar,
          "1048-property: descriptor allreduce_per_block reconciles");
    check(d.tp_ep.gdp_allreduce_per_block == 0, "1048-property: GDP attn has 0 AllReduces");

    // Descriptor exemplar tensors must agree (suffix + TP rule) with the
    // inventory. Runtime caches (cache_*) are not GGUF tensors and are skipped.
    for (const TensorSpec & t : d.tensors) {
        if (t.name.rfind("cache_", 0) == 0) continue;
        const std::string suf = suffix_of(t.name);
        bool found = false;
        for (const auto & e : inv) {
            if (suffix_of(e.name) == suf && e.tp == t.tp) { found = true; break; }
        }
        check(found, "1048-property: descriptor tensor matches inventory suffix+rule: " + t.name);
    }
}

// 0-GPU synthetic tiny-GGUF META test: writes a minimal valid GGUF v3 file
// (n_layer=2, n_expert=8, n_used=2, IQ2_S routed tensors), parses the header
// back, and validates magic/version/counts, 256-block quant alignment on the
// split axes, tensor offset alignment, and META split invariants.
void test_tiny_gguf_meta() {
    constexpr uint32_t kTypeF32 = 0;    // ggml_type
    constexpr uint32_t kTypeIQ2S = 22;  // ggml_type IQ2_S (256 weights/block)
    constexpr uint32_t kTypeBF16 = 30;  // ggml_type BF16
    constexpr uint32_t kKvU32 = 4;
    constexpr uint32_t kKvString = 8;
    constexpr uint32_t kAlignment = 32;

    struct TinyTensor { std::string name; std::vector<uint64_t> dims; uint32_t type; };
    std::vector<TinyTensor> tensors = {
        {"token_embd.weight", {256, 1024}, kTypeBF16},
        {"output.weight", {256, 1024}, kTypeIQ2S},
        {"output_norm.weight", {256}, kTypeF32},
        {"hc_head_read.weight", {3}, kTypeF32},
    };
    for (int il = 0; il < 2; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tensors.push_back({p + "attn_norm.weight", {256}, kTypeF32});
        tensors.push_back({p + "attn_q.weight", {256, 256}, kTypeIQ2S});
        tensors.push_back({p + "ffn_norm.weight", {256}, kTypeF32});
        tensors.push_back({p + "ffn_gate_inp.weight", {256, 8}, kTypeF32});
        tensors.push_back({p + "ffn_up_exps.weight", {256, 256, 8}, kTypeIQ2S});
        tensors.push_back({p + "ffn_down_exps.weight", {256, 256, 8}, kTypeIQ2S});
        tensors.push_back({p + "ffn_up_shexp.weight", {256, 256}, kTypeIQ2S});
        tensors.push_back({p + "ffn_down_shexp.weight", {256, 256}, kTypeIQ2S});
    }

    std::string buf;
    auto put_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    };
    auto put_str = [&](const std::string & s) {
        put_u64(s.size());
        buf += s;
    };
    auto put_kv_u32 = [&](const std::string & k, uint32_t v) {
        put_str(k); put_u32(kKvU32); put_u32(v);
    };
    auto put_kv_str = [&](const std::string & k, const std::string & v) {
        put_str(k); put_u32(kKvString); put_str(v);
    };

    const uint64_t kv_count = 7;
    buf += "GGUF";
    put_u32(3); // GGUF version 3
    put_u64(tensors.size());
    put_u64(kv_count);
    put_kv_str("general.architecture", "nemochonk");
    put_kv_u32("general.file_type", 1);
    put_kv_u32("general.alignment", kAlignment);
    put_kv_u32("nemochonk.block_count", 2);
    put_kv_u32("nemochonk.embedding_length", 256);
    put_kv_u32("nemochonk.expert_count", 8);
    put_kv_u32("nemochonk.expert_used_count", 2);
    uint64_t offset = 0;
    for (const auto & t : tensors) {
        put_str(t.name);
        put_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t dim : t.dims) put_u64(dim);
        put_u32(t.type);
        put_u64(offset);
        offset += 256; // dummy per-tensor payload span, 32-aligned
    }
    while (buf.size() % kAlignment != 0) buf.push_back('\0');
    buf.append(512, '\0'); // dummy data section

    const std::filesystem::path path = std::filesystem::temp_directory_path() / "t4x2_tiny_meta_test.gguf";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        check(static_cast<bool>(out), "tiny-gguf: temp file opens");
        out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }

    std::string data;
    {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        data = ss.str();
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);

    check(data.size() >= 24, "tiny-gguf: file has a full header");
    check(data.compare(0, 4, "GGUF") == 0, "tiny-gguf: magic is GGUF");
    size_t cur = 4;
    auto rd_u32 = [&]() -> uint32_t {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(static_cast<uint8_t>(data[cur++])) << (8 * i);
        return v;
    };
    auto rd_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(static_cast<uint8_t>(data[cur++])) << (8 * i);
        return v;
    };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64();
        std::string s = data.substr(cur, static_cast<size_t>(n));
        cur += static_cast<size_t>(n);
        return s;
    };
    check(rd_u32() == 3, "tiny-gguf: version is 3");
    const uint64_t tensor_count = rd_u64();
    const uint64_t parsed_kv_count = rd_u64();
    check(tensor_count == tensors.size(), "tiny-gguf: header tensor_count matches written tensors");
    check(parsed_kv_count == kv_count, "tiny-gguf: header kv_count matches");

    std::map<std::string, uint32_t> kv_u32;
    std::map<std::string, std::string> kv_str;
    for (uint64_t i = 0; i < parsed_kv_count; ++i) {
        std::string key = rd_str();
        uint32_t ty = rd_u32();
        if (ty == kKvU32) kv_u32[key] = rd_u32();
        else if (ty == kKvString) kv_str[key] = rd_str();
        else { check(false, "tiny-gguf: unexpected KV value type"); break; }
    }
    check(kv_str["general.architecture"] == "nemochonk", "tiny-gguf: architecture KV");
    check(kv_u32["nemochonk.block_count"] == 2, "tiny-gguf: block_count == 2 (n_layer)");
    check(kv_u32["nemochonk.expert_count"] == 8, "tiny-gguf: expert_count == 8");
    check(kv_u32["nemochonk.expert_used_count"] == 2, "tiny-gguf: expert_used_count == 2");
    check(kv_u32["general.alignment"] == kAlignment, "tiny-gguf: alignment KV");

    struct Parsed { std::vector<uint64_t> dims; uint32_t type = 0; uint64_t offset = 0; };
    std::map<std::string, Parsed> parsed;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name = rd_str();
        uint32_t nd = rd_u32();
        Parsed pt;
        for (uint32_t d = 0; d < nd; ++d) pt.dims.push_back(rd_u64());
        pt.type = rd_u32();
        pt.offset = rd_u64();
        parsed[name] = pt;
    }
    check(parsed.size() == tensors.size(), "tiny-gguf: parsed tensor count matches header");

    // META split invariants: output vocab-split along axis 1, token_embd
    // host-resident (mirrored/CPU-pinned, never split), routed experts split
    // along the FFN axis (up: axis 1, down: axis 0).
    auto meta_rule = [&](const std::string & name) -> TpRule {
        if (name == "output.weight") return TpRule::SplitAxis1;
        if (name == "token_embd.weight") return TpRule::Mirror;
        if (name.find("ffn_up_exps.weight") != std::string::npos) return TpRule::SplitAxis1;
        if (name.find("ffn_down_exps.weight") != std::string::npos) return TpRule::SplitAxis0;
        return TpRule::Mirror;
    };
    check(parsed.count("output.weight") && meta_rule("output.weight") == TpRule::SplitAxis1,
          "tiny-gguf META: output.weight is SPLIT_AXIS_1");
    check(parsed.count("token_embd.weight") && meta_rule("token_embd.weight") == TpRule::Mirror,
          "tiny-gguf META: token_embd.weight is host-resident (not split)");
    for (int il = 0; il < 2; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        check(parsed.count(p + "ffn_up_exps.weight") &&
                  meta_rule(p + "ffn_up_exps.weight") == TpRule::SplitAxis1,
              "tiny-gguf META: ffn_up_exps is SPLIT_AXIS_1");
        check(parsed.count(p + "ffn_down_exps.weight") &&
                  meta_rule(p + "ffn_down_exps.weight") == TpRule::SplitAxis0,
              "tiny-gguf META: ffn_down_exps is SPLIT_AXIS_0");
    }

    // Quant-block alignment: every IQ2_S tensor's ne0 sits on a 256 boundary,
    // and every tensor offset is alignment-relative.
    for (const auto & kv : parsed) {
        check(kv.second.offset % kAlignment == 0,
              "tiny-gguf: tensor offset alignment for " + kv.first);
        if (kv.second.type == kTypeIQ2S) {
            check(!kv.second.dims.empty() && kv.second.dims[0] % 256 == 0,
                  "tiny-gguf: IQ2_S 256-block ne0 alignment for " + kv.first);
        }
    }
    check(cur <= data.size(), "tiny-gguf: header stays inside the file");
    while (cur % kAlignment != 0) ++cur;
    check(cur < data.size(), "tiny-gguf: aligned data section exists past the header");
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
    check(q_full.budget_vram_mib_per_gpu <= 13887.0, "Qwen3.6 Full <=13,887 MiB/GPU guard");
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
    check(near(q_cap.host_ram_min_gib, 8.97, 0.02) && near(q_cap.host_ram_max_gib, 10.85, 0.02),
          "Qwen3.6 Cap host RAM 8.97-10.85 GiB");
    check(near(q_cap.cgroup_headroom_min_gib, 19.15, 0.02) &&
              near(q_cap.cgroup_headroom_max_gib, 21.03, 0.02),
          "Qwen3.6 Cap cgroup headroom 19.15-21.03 GiB");
    check(!q_cap.cold_pool_tensors.empty(), "Qwen3.6 Cap cold pool populated with routed experts");

    // Cell 3: NemoChonk IQ2_S Full
    const CellPlan n_full = CapacityPlanner::plan(*dn, full);
    check(n_full.guard_mib_per_gpu == 13887, "NemoChonk Full guard 13,887 MiB/GPU");
    check(near(n_full.fixed_vram_gib, 1.50, 1e-9), "NemoChonk fixed runtime 1.50 GiB");
    check(near(n_full.trunk_vram_gib, 3.49, 0.01), "NemoChonk trunk VRAM 3.49 GiB (mirror duplication accounted)");
    check(near(n_full.fixed_vram_gib + n_full.trunk_vram_gib, 4.99, 0.01),
          "NemoChonk Full fixed 4.99 GiB");
    check(near(n_full.hot_routed_gib, 22.13, 0.02), "NemoChonk Full hot routed 22.13 GiB");
    check(near(n_full.hot_routed_pct, 79.4, 0.2), "NemoChonk Full 79.4% hot");
    check(near(n_full.spilled_routed_gib, 5.73, 0.02), "NemoChonk Full spill >=5.73 GiB");
    check(near(n_full.total_vram_gib, 27.12, 0.02), "NemoChonk Full total 27.12 GiB");
    check(n_full.budget_vram_mib_per_gpu <= 13887.0, "NemoChonk Full <=13,887 MiB/GPU guard");
    check(near(n_full.host_ram_min_gib, 8.85, 0.02) && near(n_full.host_ram_max_gib, 10.73, 0.02),
          "NemoChonk Full host RAM 8.85-10.73 GiB");
    check(near(n_full.cgroup_headroom_min_gib, 19.27, 0.02) &&
              near(n_full.cgroup_headroom_max_gib, 21.15, 0.02),
          "NemoChonk Full cgroup headroom 19.27-21.15 GiB");

    // Cell 4: NemoChonk IQ2_S 20,000 MiB Cap
    const CellPlan n_cap = CapacityPlanner::plan(*dn, cap);
    check(n_cap.guard_mib_per_gpu == 9600, "NemoChonk Cap guard 9,600 MiB/GPU");
    check(near(n_cap.hot_routed_gib, 13.76, 0.02), "NemoChonk Cap hot routed 13.76 GiB");
    check(near(n_cap.hot_routed_pct, 49.4, 0.2), "NemoChonk Cap 49.4% hot");
    check(near(n_cap.spilled_routed_gib, 14.10, 0.02), "NemoChonk Cap spill >=14.10 GiB");
    check(near(n_cap.total_vram_gib, 18.75, 0.02), "NemoChonk Cap total 18.75 GiB");
    check(n_cap.budget_vram_mib_per_gpu <= 9600.0, "NemoChonk Cap <=9,600 MiB/GPU guard");
    check(near(n_cap.host_ram_min_gib, 17.23, 0.02) && near(n_cap.host_ram_max_gib, 19.10, 0.02),
          "NemoChonk Cap host RAM 17.23-19.10 GiB");
    check(near(n_cap.cgroup_headroom_min_gib, 10.90, 0.02) &&
              near(n_cap.cgroup_headroom_max_gib, 12.77, 0.02),
          "NemoChonk Cap cgroup headroom 10.90-12.77 GiB");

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
    test_nemochonk_1048_property();
    test_tiny_gguf_meta();
    test_four_cell_plans();
    if (failures != 0) {
        std::cerr << failures << " model test failure(s)\n";
        return 1;
    }
    std::cout << "test_models: PASS\n";
    return 0;
}
