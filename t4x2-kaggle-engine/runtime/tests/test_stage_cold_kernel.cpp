#include <algorithm>
#include <cstdint>
#include <cstring>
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

struct FxCounters {
    uint64_t misses     = 0;
    uint64_t miss_bytes = 0;
};

struct StageColdOut {
    std::vector<int32_t> dst;
    std::vector<int32_t> host_hdr;      // [0] = n_copy, [1] = cnt
    std::vector<int32_t> host_payload;  // t4x2_host + 64, length 4 * cnt
    uint32_t             db[2] = {0xDEADBEEFu, 0xCAFEBABEu};
    bool                 doorbell_rung = false;
    FxCounters           fx;
};

// Serial reference matching pre-parallelization t4x2_stage_cold_kernel.
StageColdOut run_serial_reference(
        const std::vector<int32_t> & ids,
        const std::vector<int32_t> & map,
        int cnt, int e_lo, int n_hot,
        bool has_db, uint32_t req_id,
        bool has_fx, int fx_bytes) {
    StageColdOut out;
    out.dst.assign(4 * cnt, -999);
    out.host_hdr.assign(2, -777);
    out.host_payload.assign(4 * cnt, -888);

    uint32_t s_present[4] = {0, 0, 0, 0};
    const int n_exp_map = (int) map.size();
    for (int32_t e : ids) {
        if (e >= e_lo && e < e_lo + cnt) {
            s_present[(e - e_lo) >> 5] |= 1u << ((e - e_lo) & 31);
            if (has_fx) {
                const int32_t v = (e >= 0 && e < n_exp_map) ? map[e] : -1;
                if (v < 0 || v >= n_hot) {
                    out.fx.misses += 1ull;
                }
            }
        }
    }

    int n_copy = 0;
    for (int k = 0; k < cnt; ++k) {
        const int e = e_lo + k;
        const bool present = ((s_present[k >> 5] >> (k & 31)) & 1u) != 0u;
        const int32_t v = (e >= 0 && e < n_exp_map) ? map[e] : -1;
        const bool copied = present && (v < 0 || v >= n_hot);
        out.dst[k]           = n_hot + k;
        out.dst[cnt + k]     = copied ? e : -1;
        out.dst[2 * cnt + k] = -1;
        out.dst[3 * cnt + k] = copied ? n_hot + k : -1;
        n_copy += copied ? 1 : 0;
    }

    if (has_fx) {
        out.fx.miss_bytes += (uint64_t) n_copy * (uint64_t) fx_bytes;
    }

    if (has_db && n_copy > 0) {
        out.host_hdr[0] = n_copy;
        out.host_hdr[1] = cnt;
        for (int i = 0; i < 4 * cnt; ++i) {
            out.host_payload[i] = out.dst[i];
        }
        out.db[1] = 0u;
        out.db[0] = req_id;
        out.doorbell_rung = true;
    }
    return out;
}

enum MemOpKind {
    OP_HDR_WRITE,
    OP_PAYLOAD_WRITE,
    OP_SYNCTHREADS,
    OP_DB1_CLEAR,
    OP_FENCE_1,
    OP_DB0_RING,
    OP_FENCE_2,
};

// Simulates the exact 256-thread block execution of parallel t4x2_stage_cold_kernel,
// with configurable per-barrier thread order to catch any race conditions, and logs
// the exact host/doorbell memory operation sequence.
StageColdOut run_parallel_256_sim(
        const std::vector<int32_t> & ids,
        const std::vector<int32_t> & map,
        int cnt, int e_lo, int n_hot,
        bool has_db, uint32_t req_id,
        bool has_fx, int fx_bytes,
        const std::vector<int> & thread_order,
        std::vector<MemOpKind> & mem_log) {
    constexpr int BLOCK_DIM = 256;
    StageColdOut out;
    out.dst.assign(4 * cnt, -999);
    out.host_hdr.assign(2, -777);
    out.host_payload.assign(4 * cnt, -888);
    mem_log.clear();

    uint32_t s_present[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    int s_reduce[BLOCK_DIM];
    std::fill(s_reduce, s_reduce + BLOCK_DIM, -12345);
    const int n_ids = (int) ids.size();
    const int n_exp_map = (int) map.size();

    // Phase 0: init s_present
    for (int tid : thread_order) {
        if (tid < 4) {
            s_present[tid] = 0u;
        }
    }
    // __syncthreads()

    // Phase 1: parallel presence scan
    for (int tid : thread_order) {
        for (int i = tid; i < n_ids; i += BLOCK_DIM) {
            const int32_t e = ids[i];
            if (e >= e_lo && e < e_lo + cnt) {
                s_present[(e - e_lo) >> 5] |= 1u << ((e - e_lo) & 31);
                if (has_fx) {
                    const int32_t v = (e >= 0 && e < n_exp_map) ? map[e] : -1;
                    if (v < 0 || v >= n_hot) {
                        out.fx.misses += 1ull;
                    }
                }
            }
        }
    }
    // __syncthreads()

    // Phase 2: parallel dst materialization + local_copy
    for (int tid : thread_order) {
        int local_copy = 0;
        for (int k = tid; k < cnt; k += BLOCK_DIM) {
            const int e = e_lo + k;
            const bool present = ((s_present[k >> 5] >> (k & 31)) & 1u) != 0u;
            const int32_t v = (e >= 0 && e < n_exp_map) ? map[e] : -1;
            const bool copied = present && (v < 0 || v >= n_hot);
            out.dst[k]           = n_hot + k;
            out.dst[cnt + k]     = copied ? e : -1;
            out.dst[2 * cnt + k] = -1;
            out.dst[3 * cnt + k] = copied ? n_hot + k : -1;
            local_copy += copied ? 1 : 0;
        }
        s_reduce[tid] = local_copy;
    }
    // __syncthreads()

    // Phase 3: binary tree block reduction for n_copy
    for (int stride = BLOCK_DIM >> 1; stride > 0; stride >>= 1) {
        std::vector<int> snap(s_reduce, s_reduce + BLOCK_DIM);
        for (int tid : thread_order) {
            if (tid < stride) {
                s_reduce[tid] = snap[tid] + snap[tid + stride];
            }
        }
        // __syncthreads()
    }
    const int n_copy = s_reduce[0];

    // Phase 4: thread-0 forensics update + parallel host staging copy
    for (int tid : thread_order) {
        if (tid == 0 && has_fx) {
            out.fx.miss_bytes += (uint64_t) n_copy * (uint64_t) fx_bytes;
        }
    }

    if (has_db && n_copy > 0) {
        for (int tid : thread_order) {
            if (tid == 0) {
                out.host_hdr[0] = n_copy;
                out.host_hdr[1] = cnt;
                mem_log.push_back(OP_HDR_WRITE);
            }
            for (int i = tid; i < 4 * cnt; i += BLOCK_DIM) {
                out.host_payload[i] = out.dst[i];
                mem_log.push_back(OP_PAYLOAD_WRITE);
            }
        }
        // __syncthreads() before thread-0 doorbell write
        mem_log.push_back(OP_SYNCTHREADS);

        for (int tid : thread_order) {
            if (tid == 0) {
                out.db[1] = 0u;
                mem_log.push_back(OP_DB1_CLEAR);
                mem_log.push_back(OP_FENCE_1);
                out.db[0] = req_id;
                mem_log.push_back(OP_DB0_RING);
                mem_log.push_back(OP_FENCE_2);
                out.doorbell_rung = true;
            }
        }
    }
    return out;
}

void verify_doorbell_sequence(const std::vector<MemOpKind> & log, int cnt, const std::string & tag) {
    // Must contain: 1 header write + 4*cnt payload writes, ALL strictly before
    // OP_SYNCTHREADS -> OP_DB1_CLEAR -> OP_FENCE_1 -> OP_DB0_RING -> OP_FENCE_2.
    check(log.size() == (size_t) (1 + 4 * cnt + 5), tag + ": exact memory op count");
    if (log.size() < 5) return;
    const size_t sync_pos = log.size() - 5;
    int hdr_writes = 0;
    int payload_writes = 0;
    for (size_t i = 0; i < sync_pos; ++i) {
        if (log[i] == OP_HDR_WRITE) hdr_writes++;
        else if (log[i] == OP_PAYLOAD_WRITE) payload_writes++;
        else check(false, tag + ": unexpected op before __syncthreads()");
    }
    check(hdr_writes == 1, tag + ": exactly 1 header write before __syncthreads()");
    check(payload_writes == 4 * cnt, tag + ": all 4*cnt payload writes before __syncthreads()");
    check(log[sync_pos + 0] == OP_SYNCTHREADS, tag + ": __syncthreads() precedes doorbell");
    check(log[sync_pos + 1] == OP_DB1_CLEAR,   tag + ": db[1]=0 precedes fence1");
    check(log[sync_pos + 2] == OP_FENCE_1,     tag + ": fence1 precedes db[0]=req_id");
    check(log[sync_pos + 3] == OP_DB0_RING,    tag + ": db[0]=req_id precedes fence2");
    check(log[sync_pos + 4] == OP_FENCE_2,     tag + ": final fence completes doorbell");
}

void test_case(const std::string & name,
               const std::vector<int32_t> & ids,
               const std::vector<int32_t> & map,
               int cnt, int e_lo, int n_hot,
               bool has_db, uint32_t req_id, bool has_fx, int fx_bytes) {
    StageColdOut ref = run_serial_reference(ids, map, cnt, e_lo, n_hot, has_db, req_id, has_fx, fx_bytes);

    // Test 3 thread execution orderings: forward, reverse, stride-interleaved.
    std::vector<std::vector<int>> orders(3);
    for (int t = 0; t < 256; ++t) orders[0].push_back(t);
    for (int t = 255; t >= 0; --t) orders[1].push_back(t);
    for (int t = 0; t < 256; ++t) orders[2].push_back((t * 37 + 13) & 255);

    for (size_t oi = 0; oi < orders.size(); ++oi) {
        std::vector<MemOpKind> mem_log;
        StageColdOut par = run_parallel_256_sim(
            ids, map, cnt, e_lo, n_hot, has_db, req_id, has_fx, fx_bytes, orders[oi], mem_log);
        const std::string tag = name + "[order=" + std::to_string(oi) + "]";

        check(par.dst == ref.dst, tag + ": dst planes bit-identical");
        check(par.host_hdr == ref.host_hdr, tag + ": host header [n_copy, cnt] bit-identical");
        check(par.host_payload == ref.host_payload, tag + ": host + 64 payload bit-identical");
        check(par.db[0] == ref.db[0] && par.db[1] == ref.db[1], tag + ": doorbell state bit-identical");
        check(par.doorbell_rung == ref.doorbell_rung, tag + ": doorbell trigger bit-identical");
        check(par.fx.misses == ref.fx.misses && par.fx.miss_bytes == ref.fx.miss_bytes,
              tag + ": forensics counters bit-identical");
        if (ref.doorbell_rung) {
            verify_doorbell_sequence(mem_log, cnt, tag);
        } else {
            check(mem_log.empty(), tag + ": zero host/doorbell writes when n_copy==0 or db==null");
        }
    }
}

} // namespace

int main() {
    // Build a 512-expert map: [0..n_hot) pinned hot, [n_hot..512) cold (-1).
    auto make_map = [](int n_expert, int n_hot) {
        std::vector<int32_t> m(n_expert, -1);
        for (int e = 0; e < n_hot && e < n_expert; ++e) m[e] = e;
        return m;
    };

    // Sweep cnt values up to 128, including Cap20 (73), Full (96), and boundary values (1, 31, 32, 33, 64, 127, 128).
    const int cnts[] = {1, 7, 31, 32, 33, 64, 73, 96, 127, 128};
    for (int cnt : cnts) {
        const int n_hot = (cnt == 73) ? 146 : 277;
        const int e_lo  = n_hot;
        auto map = make_map(512, n_hot);

        // Dense mixed IDs with duplicates, out-of-range hot hits, and cold misses.
        std::vector<int32_t> ids;
        for (int tok = 0; tok < 256; ++tok) {
            ids.push_back(tok % n_hot);                           // hot hit
            ids.push_back(e_lo + ((tok * 5) % cnt));              // cold miss in range
            ids.push_back(e_lo + ((tok * 11 + 3) % cnt));         // duplicate cold miss
            ids.push_back(511);                                   // possibly outside [e_lo, e_lo+cnt)
        }
        test_case("cnt_" + std::to_string(cnt), ids, map, cnt, e_lo, n_hot, true, 0x100u + (uint32_t) cnt, true, 65536);

        // All-128 active (every slot in [e_lo, e_lo+cnt) copied).
        std::vector<int32_t> all_active;
        for (int k = 0; k < cnt; ++k) all_active.push_back(e_lo + k);
        test_case("all_active_cnt_" + std::to_string(cnt), all_active, map, cnt, e_lo, n_hot, true, 0x200u + (uint32_t) cnt, true, 4096);
    }

    // Zero-miss case: all IDs are hot -> n_copy == 0 -> doorbell must NOT ring.
    {
        auto map = make_map(512, 277);
        std::vector<int32_t> hot_only = {0, 1, 50, 276, 276, 42};
        test_case("zero_miss_hot_only", hot_only, map, 96, 277, 277, true, 0x999u, true, 65536);
    }

    // Empty ids -> n_copy == 0 -> doorbell must NOT ring.
    {
        auto map = make_map(512, 277);
        test_case("empty_ids", {}, map, 128, 277, 277, true, 0x888u, false, 0);
    }

    // Null doorbell (has_db == false) -> dst populated, host/doorbell untouched.
    {
        auto map = make_map(512, 146);
        std::vector<int32_t> ids = {146, 150, 218};
        test_case("null_doorbell", ids, map, 73, 146, 146, false, 0u, false, 0);
    }

    if (failures > 0) {
        std::cerr << "test_stage_cold_kernel: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_stage_cold_kernel: PASS\n";
    return 0;
}
