#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

enum SplitAxis {
    SPLIT_AXIS_MIRRORED = 0,
    SPLIT_AXIS_0        = 1,
    SPLIT_AXIS_1        = 2,
    SPLIT_AXIS_PARTIAL  = 3,
};

enum TensorOp {
    OP_NONE       = 0,
    OP_CUSTOM     = 1,
    OP_MUL_MAT_ID = 2,
    OP_MUL_MAT    = 3,
    OP_ADD        = 4,
    OP_RESHAPE    = 5,
    OP_MUL        = 6,
};

enum TensorType {
    TYPE_BF16 = 0,
    TYPE_F32  = 1,
    TYPE_I32  = 2,
};

static constexpr int MAX_SRC = 4;

struct MockTensor {
    TensorOp   op       = OP_NONE;
    TensorType type     = TYPE_BF16;
    SplitAxis  axis     = SPLIT_AXIS_MIRRORED;
    int64_t    ne[4]    = {4096, 256, 1, 1};
    bool       is_host  = false;
    MockTensor * view_src = nullptr;
    MockTensor * src[MAX_SRC] = {nullptr, nullptr, nullptr, nullptr};
    // Per-backend compute flags (2 GPUs).
    bool       compute[2] = {true, true};
};

struct MockGraph {
    std::vector<MockTensor *> nodes;
    std::vector<int>          use_counts;

    int add(MockTensor * t) {
        int idx = (int) nodes.size();
        nodes.push_back(t);
        return idx;
    }

    void finalize_use_counts() {
        const int n = (int) nodes.size();
        use_counts.assign(n, 0);
        for (int k = 0; k < n; ++k) {
            MockTensor * t = nodes[k];
            for (int p = 0; p < k; ++p) {
                if (t->view_src == nodes[p]) {
                    use_counts[p]++;
                }
                for (int s = 0; s < MAX_SRC; ++s) {
                    if (t->src[s] == nodes[p]) {
                        use_counts[p]++;
                    }
                }
            }
        }
    }
};

bool same_shape(const MockTensor * a, const MockTensor * b) {
    for (int d = 0; d < 4; ++d) {
        if (a->ne[d] != b->ne[d]) return false;
    }
    return true;
}

// Mirrors ggml_backend_meta_graph_compute linear-time O(N_nodes) consumer lookup
// table + get_i_delayed logic from t4x2_tp_moe_cache.patch, with work counter.
struct FusionResult {
    std::vector<int> allreduce_nodes;
    size_t           total_steps = 0;
};

FusionResult run_linear_meta_fusion(const MockGraph & g) {
    FusionResult res;
    const int n_nodes = (int) g.nodes.size();
    constexpr size_t n_backends = 2;

    size_t ht_cap = 16;
    while (ht_cap < (size_t) n_nodes * 2) {
        ht_cap <<= 1;
    }
    const size_t ht_mask = ht_cap - 1;
    std::vector<const MockTensor *> ht_keys(ht_cap, nullptr);
    std::vector<int>                ht_vals(ht_cap, -1);

    auto ht_hash = [&](const MockTensor * p) -> size_t {
        size_t h = (size_t) (uintptr_t) p;
        h ^= h >> 16;
        h *= 0x45d9f3bu;
        h ^= h >> 16;
        return h & ht_mask;
    };
    auto ht_insert = [&](const MockTensor * p, int idx) {
        size_t slot = ht_hash(p);
        while (ht_keys[slot] != nullptr && ht_keys[slot] != p) {
            slot = (slot + 1) & ht_mask;
            res.total_steps++;
        }
        ht_keys[slot] = p;
        ht_vals[slot] = idx;
    };
    auto ht_find = [&](const MockTensor * p) -> int {
        if (p == nullptr) return -1;
        size_t slot = ht_hash(p);
        while (ht_keys[slot] != nullptr) {
            res.total_steps++;
            if (ht_keys[slot] == p) return ht_vals[slot];
            slot = (slot + 1) & ht_mask;
        }
        return -1;
    };

    // Simple linear-op branch delay (matches get_i_delayed_branch walking RESHAPE/MUL).
    auto get_i_delayed_branch = [&](int i) -> int {
        int cur = i;
        while (cur + 1 < n_nodes && g.use_counts[cur] == 1) {
            MockTensor * next = g.nodes[cur + 1];
            if ((next->op == OP_RESHAPE || next->op == OP_MUL) &&
                next->src[0] == g.nodes[cur] && next->axis == SPLIT_AXIS_MIRRORED) {
                cur = cur + 1;
                res.total_steps++;
            } else {
                break;
            }
        }
        return cur;
    };

    std::vector<int> single_consumer(n_nodes, -1);
    std::vector<int> partial_prefix(n_nodes + 1, 0);
    std::vector<int> partial_origin(n_nodes, -1);

    for (int k = 0; k < n_nodes; ++k) {
        res.total_steps++;
        MockTensor * t = g.nodes[k];
        ht_insert(t, k);
        if (t->view_src != nullptr) {
            const int vp = ht_find(t->view_src);
            if (vp >= 0 && vp < k) {
                single_consumer[vp] = -2;
            }
        }
        for (int s = 0; s < MAX_SRC; ++s) {
            const int sp = ht_find(t->src[s]);
            if (sp >= 0 && sp < k) {
                single_consumer[sp] = (single_consumer[sp] == -1) ? k : -2;
            }
        }
        const bool is_host_view = t->view_src != nullptr && t->view_src->op == OP_NONE && t->view_src->is_host;
        const bool is_part = !is_host_view && t->axis == SPLIT_AXIS_PARTIAL;
        partial_prefix[k + 1] = partial_prefix[k] + (is_part ? 1 : 0);
        if (is_part) {
            const int d = get_i_delayed_branch(k);
            if (d >= k && d < n_nodes) {
                partial_origin[d] = k;
            }
        }
    }

    auto get_i_delayed = [&](const int i) -> int {
        int cur_idx = get_i_delayed_branch(i);
        int best_idx = cur_idx;
        int fused_partials = 1;
        while (true) {
            res.total_steps++;
            const int sum_idx = single_consumer[cur_idx];
            if (sum_idx < 0 || g.use_counts[cur_idx] != 1) {
                return best_idx;
            }

            MockTensor * node = g.nodes[cur_idx];
            MockTensor * sum  = g.nodes[sum_idx];
            if (sum->op != OP_ADD || sum->axis != SPLIT_AXIS_MIRRORED) {
                return best_idx;
            }

            MockTensor * other = (sum->src[0] == node) ? sum->src[1]
                               : (sum->src[1] == node) ? sum->src[0]
                               : nullptr;
            if (other == nullptr || !same_shape(node, other) || node->type != other->type || sum->type != node->type) {
                return best_idx;
            }

            const int i_other_delayed = ht_find(other);
            if (i_other_delayed <= i || i_other_delayed >= sum_idx) {
                return best_idx;
            }
            if (single_consumer[i_other_delayed] != sum_idx || g.use_counts[i_other_delayed] != 1) {
                return best_idx;
            }

            const int i_other = partial_origin[i_other_delayed];
            if (i_other <= i || i_other > i_other_delayed) {
                return best_idx;
            }

            bool same_compute = true;
            for (size_t j = 0; j < n_backends; ++j) {
                if (g.nodes[i]->compute[j] != g.nodes[i_other]->compute[j]) {
                    same_compute = false;
                    break;
                }
            }
            if (!same_compute) {
                return best_idx;
            }

            fused_partials++;
            const int next_cur = get_i_delayed_branch(sum_idx);
            if (fused_partials == partial_prefix[next_cur + 1] - partial_prefix[i]) {
                best_idx = next_cur;
            }
            cur_idx = next_cur;
        }
    };

    for (int i = 0; i < n_nodes; ++i) {
        MockTensor * t = g.nodes[i];
        const bool is_host_view = t->view_src != nullptr && t->view_src->op == OP_NONE && t->view_src->is_host;
        if (!is_host_view && t->axis == SPLIT_AXIS_PARTIAL) {
            const int i_delayed = get_i_delayed(i);
            res.allreduce_nodes.push_back(i_delayed);
            i = i_delayed;
        }
    }
    return res;
}

// Helper: arena owning MockTensors for a test graph.
struct GraphBuilder {
    std::vector<MockTensor> storage;
    MockGraph               g;

    explicit GraphBuilder(size_t reserve_n) { storage.reserve(reserve_n); }

    MockTensor * emit(TensorOp op, SplitAxis axis, MockTensor * s0 = nullptr, MockTensor * s1 = nullptr,
                      TensorType type = TYPE_BF16) {
        storage.push_back(MockTensor{});
        MockTensor * t = &storage.back();
        t->op = op;
        t->axis = axis;
        t->type = type;
        t->src[0] = s0;
        t->src[1] = s1;
        g.add(t);
        return t;
    }
};

void test_28_layer_multipass_interleaved() {
    // Full cell: n_hot=277, n_stage=96, n_expert=512 -> 1 hot + 3 cold passes = 4 passes/layer + 1 shared.
    // Cap20 cell: n_hot=146, n_stage=73, n_expert=512 -> 1 hot + 6 cold passes = 7 passes/layer + 1 shared.
    for (int cold_passes : {3, 6}) {
        const int n_layers = 28;
        GraphBuilder b(4096);
        MockTensor * residual = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
        std::vector<int> expected_ar_indices;

        for (int il = 0; il < n_layers; ++il) {
            MockTensor * map_hot = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, residual);
            MockTensor * out_raw = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, map_hot);
            MockTensor * out     = b.emit(OP_MUL, SPLIT_AXIS_MIRRORED, out_raw);
            for (int p = 0; p < cold_passes; ++p) {
                MockTensor * stage = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, residual);
                MockTensor * hc    = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, stage);
                MockTensor * fill  = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, hc);
                MockTensor * map_c = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, fill);
                MockTensor * pr    = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, map_c);
                MockTensor * part  = b.emit(OP_MUL, SPLIT_AXIS_MIRRORED, pr);
                out = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out, part);
            }
            // Shared expert branch (also PARTIAL), added to routed output.
            MockTensor * shared = b.emit(OP_MUL_MAT, SPLIT_AXIS_PARTIAL, residual);
            MockTensor * moe_sum = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out, shared);
            expected_ar_indices.push_back((int) b.g.nodes.size() - 1);
            // Residual add with MIRRORED residual stream (must NOT absorb further).
            residual = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, residual, moe_sum);
        }

        b.g.finalize_use_counts();
        FusionResult res = run_linear_meta_fusion(b.g);
        check((int) res.allreduce_nodes.size() == n_layers,
              "interleaved cold_passes=" + std::to_string(cold_passes) + " emits exactly 28 AllReduces");
        check(res.allreduce_nodes == expected_ar_indices,
              "interleaved cold_passes=" + std::to_string(cold_passes) + " places AllReduce after final layer add");
    }
}

void test_deferred_add_order_still_fuses() {
    // Even if ADDs are emitted after all cold passes (pre-fix build_experts_impl order),
    // linear consumer lookup + partial_prefix fuses all passes into 1 AllReduce.
    GraphBuilder b(256);
    MockTensor * residual = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
    MockTensor * out0 = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, residual);
    MockTensor * p1   = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, residual);
    MockTensor * p2   = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, residual);
    MockTensor * p3   = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, residual);
    MockTensor * a1   = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out0, p1);
    MockTensor * a2   = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, a1, p2);
    MockTensor * a3   = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, a2, p3);
    const int expected_idx = (int) b.g.nodes.size() - 1;
    b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, residual, a3);

    b.g.finalize_use_counts();
    FusionResult res = run_linear_meta_fusion(b.g);
    check(res.allreduce_nodes.size() == 1, "deferred-ADD 4-pass chain fuses into 1 AllReduce");
    check(!res.allreduce_nodes.empty() && res.allreduce_nodes[0] == expected_idx,
          "deferred-ADD AllReduce placed at final add3");
}

void test_non_moe_partial_preserved() {
    // Dense MLP + attention PARTIAL projections added to MIRRORED residual must NOT fuse together.
    GraphBuilder b(64);
    MockTensor * x = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
    MockTensor * attn_out = b.emit(OP_MUL_MAT, SPLIT_AXIS_PARTIAL, x);
    const int attn_idx = (int) b.g.nodes.size() - 1;
    MockTensor * x1 = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, x, attn_out);
    MockTensor * mlp_out = b.emit(OP_MUL_MAT, SPLIT_AXIS_PARTIAL, x1);
    const int mlp_idx = (int) b.g.nodes.size() - 1;
    b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, x1, mlp_out);

    b.g.finalize_use_counts();
    FusionResult res = run_linear_meta_fusion(b.g);
    check(res.allreduce_nodes.size() == 2, "non-MoE attention + dense MLP emit 2 separate AllReduces");
    if (res.allreduce_nodes.size() == 2) {
        check(res.allreduce_nodes[0] == attn_idx, "attention AllReduce stays at attn_out");
        check(res.allreduce_nodes[1] == mlp_idx, "dense MLP AllReduce stays at mlp_out");
    }
}

void test_unrelated_partial_not_skipped() {
    // A truly unrelated PARTIAL node (not added into the sum chain) between out0 and p1
    // must never have its AllReduce dropped.
    GraphBuilder b(64);
    MockTensor * x = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
    MockTensor * out0 = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
    const int out0_idx = (int) b.g.nodes.size() - 1;
    MockTensor * unrelated = b.emit(OP_MUL_MAT, SPLIT_AXIS_PARTIAL, x);
    const int unrel_idx = (int) b.g.nodes.size() - 1;
    MockTensor * p1 = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
    const int p1_idx = (int) b.g.nodes.size() - 1;
    MockTensor * sum = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out0, p1);
    b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, x, unrelated); // independent consumer of unrelated
    b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, x, sum);

    b.g.finalize_use_counts();
    FusionResult res = run_linear_meta_fusion(b.g);
    check(res.allreduce_nodes.size() == 3, "unrelated PARTIAL prevents skipping any AllReduce");
    if (res.allreduce_nodes.size() == 3) {
        check(res.allreduce_nodes[0] == out0_idx, "out0 keeps its AllReduce");
        check(res.allreduce_nodes[1] == unrel_idx, "unrelated keeps its AllReduce");
        check(res.allreduce_nodes[2] == p1_idx, "p1 keeps its AllReduce");
    }
}

void test_mismatched_compute_and_multi_use_rejected() {
    // Mismatched backend compute flags must not fuse.
    {
        GraphBuilder b(32);
        MockTensor * x = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
        MockTensor * out0 = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
        MockTensor * p1   = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
        p1->compute[1] = false;
        b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out0, p1);
        b.g.finalize_use_counts();
        FusionResult res = run_linear_meta_fusion(b.g);
        check(res.allreduce_nodes.size() == 2, "mismatched backend compute flags do not fuse");
    }
    // Multi-use node must not fuse.
    {
        GraphBuilder b(32);
        MockTensor * x = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);
        MockTensor * out0 = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
        MockTensor * p1   = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, x);
        MockTensor * sum  = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out0, p1);
        b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, sum, out0); // second consumer of out0
        b.g.finalize_use_counts();
        FusionResult res = run_linear_meta_fusion(b.g);
        check(res.allreduce_nodes.size() == 2, "multi-use PARTIAL node does not fuse");
    }
}

void test_linear_scaling_20k_nodes() {
    // 28 layers * 4 passes with 175 non-partial nodes between each pass (~20,000 nodes total).
    // O(N^2) forward scan would perform ~200,000,000 steps; O(N) table must stay well under 20 * N.
    const int n_layers = 28;
    const int filler_per_pass = 175;
    GraphBuilder b(25000);
    MockTensor * residual = b.emit(OP_NONE, SPLIT_AXIS_MIRRORED);

    for (int il = 0; il < n_layers; ++il) {
        MockTensor * out = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, residual);
        for (int p = 0; p < 3; ++p) {
            MockTensor * cur = residual;
            for (int f = 0; f < filler_per_pass; ++f) {
                cur = b.emit(OP_CUSTOM, SPLIT_AXIS_MIRRORED, cur);
            }
            MockTensor * part = b.emit(OP_MUL_MAT_ID, SPLIT_AXIS_PARTIAL, cur);
            out = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, out, part);
        }
        residual = b.emit(OP_ADD, SPLIT_AXIS_MIRRORED, residual, out);
    }

    // Use linear O(N) use-count computation directly here since the graph has ~15k nodes.
    const int n = (int) b.g.nodes.size();
    b.g.use_counts.assign(n, 0);
    // Count uses in O(N) via pointer->index map (same as ggml_cgraph hash set).
    size_t cap = 16;
    while (cap < (size_t) n * 2) cap <<= 1;
    std::vector<const MockTensor *> keys(cap, nullptr);
    std::vector<int> vals(cap, -1);
    auto hfn = [&](const MockTensor * p) {
        size_t h = (size_t) (uintptr_t) p;
        h ^= h >> 16; h *= 0x45d9f3bu; h ^= h >> 16;
        return h & (cap - 1);
    };
    for (int k = 0; k < n; ++k) {
        size_t s = hfn(b.g.nodes[k]);
        while (keys[s] != nullptr) s = (s + 1) & (cap - 1);
        keys[s] = b.g.nodes[k];
        vals[s] = k;
        for (int si = 0; si < MAX_SRC; ++si) {
            const MockTensor * src = b.g.nodes[k]->src[si];
            if (!src) continue;
            size_t slot = hfn(src);
            while (keys[slot] != nullptr) {
                if (keys[slot] == src) { b.g.use_counts[vals[slot]]++; break; }
                slot = (slot + 1) & (cap - 1);
            }
        }
    }

    FusionResult res = run_linear_meta_fusion(b.g);
    check((int) res.allreduce_nodes.size() == n_layers, "20k-node graph emits exactly 28 AllReduces");
    check(res.total_steps < (size_t) n * 20,
          "linear O(N_nodes) work bound: steps=" + std::to_string(res.total_steps) +
          " n_nodes=" + std::to_string(n));
}

} // namespace

int main() {
    test_28_layer_multipass_interleaved();
    test_deferred_add_order_still_fuses();
    test_non_moe_partial_preserved();
    test_unrelated_partial_not_skipped();
    test_mismatched_compute_and_multi_use_rejected();
    test_linear_scaling_20k_nodes();

    if (failures > 0) {
        std::cerr << "test_partial_fusion: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_partial_fusion: PASS\n";
    return 0;
}
