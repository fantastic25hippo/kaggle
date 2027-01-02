package tests

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// extractAddedBlock extracts contiguous added ('+') C++ lines from patchText
// starting at the line containing startNeedle through the first line matching endExact.
func extractAddedBlock(t *testing.T, patchText, startNeedle, endExact string) string {
	t.Helper()
	var out []string
	capturing := false
	for _, line := range strings.Split(patchText, "\n") {
		if !strings.HasPrefix(line, "+") || strings.HasPrefix(line, "+++") {
			if capturing {
				break
			}
			continue
		}
		code := line[1:]
		if !capturing {
			if strings.Contains(code, startNeedle) {
				capturing = true
				out = append(out, code)
			}
			continue
		}
		out = append(out, code)
		if code == endExact {
			return strings.Join(out, "\n")
		}
	}
	t.Fatalf("failed to extract block starting with %q ending with %q", startNeedle, endExact)
	return ""
}

func TestT4X2HostCallIndexAndEnvCache(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("g++"); err != nil {
		t.Skip("g++ not found in PATH")
	}

	root := repoRoot(t)
	trapsPath := filepath.Join(root, "t4x2-kaggle-engine", "patches", "t4x2_traps_a1_c.patch")
	trapsBytes, err := os.ReadFile(trapsPath)
	if err != nil {
		t.Fatalf("read %s: %v", trapsPath, err)
	}
	trapsText := string(trapsBytes)

	// Extract the exact patched struct members and functions from t4x2_traps_a1_c.patch
	// so reverting either the hash index or the atomic mode guard fails this test.
	cuhMembers := extractAddedBlock(t, trapsText, "struct t4x2_req_key", "    bool t4x2_has_non_direct = false;")
	modeAndReqHelpers := extractAddedBlock(t, trapsText, "static int t4x2_host_call_mode()", "    return req;") + "\n}"
	bindFunc := extractAddedBlock(t, trapsText, "void ggml_cuda_internal_t4x2_bind(", "}")

	harness := fmt.Sprintf(`
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static std::atomic<int> g_setenv_calls{0};
static int t4x2_test_setenv(const char * name, const char * val, int overwrite) {
    g_setenv_calls.fetch_add(1, std::memory_order_relaxed);
    return ::setenv(name, val, overwrite);
}
#define setenv t4x2_test_setenv

struct ggml_tensor {
    const char * op_id = nullptr;
    ggml_tensor * src[4] = {};
    int32_t op_params[16] = {};
};
struct ggml_cgraph {
    int n_nodes = 0;
    ggml_tensor ** nodes = nullptr;
};
struct ggml_cuda_internal_async {
    struct host_request {
        ggml_cuda_internal_async * as = nullptr;
        void (*fn)(void *) = nullptr;
        void * user = nullptr;
    };
    std::vector<std::unique_ptr<host_request>> requests;
    uint32_t * t4x2_db_host = nullptr;
    unsigned long long t4x2_db_dev = 0x1000;
    std::thread t4x2_worker;
    std::atomic<bool> t4x2_stop{false};
    std::mutex t4x2_mtx;
%s
};
struct ggml_backend_cuda_context {
    int device = 0;
    ggml_cuda_internal_async * internal_async = nullptr;
};

#define GGML_INTERNAL_OP_PARAMS 0
#define T4X2_HOST_ARGS_DIRECT 0x40000000

static const char * ggml_internal_op_id(const ggml_tensor * t) { return t->op_id; }
static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2 * i], sizeof(addr));
    return (void *) (intptr_t) addr;
}
static bool t4x2_memop_alloc(ggml_cuda_internal_async & as) {
    as.t4x2_db_dev = 0x1000;
    return true;
}
static void t4x2_memop_worker(ggml_cuda_internal_async * as) {
    while (!as->t4x2_stop.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

%s

%s

static void cb_a(void *) {}
static void cb_b(void *) {}

int main() {
    using clk = std::chrono::steady_clock;

    // 1. Verify 1-based req_id mapping and deduplication across bind + find_or_create.
    {
        ggml_cuda_internal_async as;
        ggml_backend_cuda_context ctx{0, &as};
        char host_buf[64] = {};
        ggml_tensor assign0{}, hc0{}, assign1{}, hc1{}, assign2{}, hc2{};
        assign0.op_id = "ggml_internal_cache_assign";
        assign1.op_id = "ggml_internal_cache_assign";
        assign2.op_id = "ggml_internal_cache_assign";
        auto setup = [&](ggml_tensor & hc, ggml_tensor & a, void (*fn)(void *), uintptr_t user) {
            hc.op_id = "ggml_internal_host_call";
            hc.src[0] = &a;
            int64_t a0 = (intptr_t) host_buf;
            int64_t a1 = (intptr_t) fn;
            int64_t a2 = (intptr_t) user;
            memcpy(&hc.op_params[0], &a0, sizeof(a0));
            memcpy(&hc.op_params[2], &a1, sizeof(a1));
            memcpy(&hc.op_params[4], &a2, sizeof(a2));
            hc.op_params[6] = T4X2_HOST_ARGS_DIRECT | 32;
            hc.op_params[7] = 16;
        };
        setup(hc0, assign0, &cb_a, 0x1000);
        setup(hc1, assign1, &cb_a, 0x2000);
        setup(hc2, assign2, &cb_b, 0x1000);
        ggml_tensor * nodes[3] = { &hc0, &hc1, &hc2 };
        ggml_cgraph g{3, nodes};
        ggml_cuda_internal_t4x2_bind(ctx, &g);
        if (as.requests.size() != 3) {
            fprintf(stderr, "FAIL: expected 3 requests, got %%zu\n", as.requests.size());
            return 1;
        }
        if (as.t4x2_bound_assign[&assign0].req_id != 1 ||
            as.t4x2_bound_assign[&assign1].req_id != 2 ||
            as.t4x2_bound_assign[&assign2].req_id != 3) {
            fprintf(stderr, "FAIL: unexpected 1-based req_id assignment\n");
            return 1;
        }
        uint32_t id = 0;
        auto * r = t4x2_find_or_create_request(as, &cb_a, (void *) (uintptr_t) 0x2000, &id);
        if (id != 2 || r != as.requests[1].get() || as.requests.size() != 3) {
            fprintf(stderr, "FAIL: deduplication mismatch id=%%u size=%%zu\n", id, as.requests.size());
            return 1;
        }
        as.t4x2_stop.store(true, std::memory_order_release);
        if (as.t4x2_worker.joinable()) as.t4x2_worker.join();
    }

    // 2. Benchmark ggml_cuda_internal_t4x2_bind across R = 64, 128, 256, 512.
    double ns_per_node_64 = 0.0;
    double ns_per_node_512 = 0.0;
    for (int R : {64, 128, 256, 512}) {
        ggml_cuda_internal_async as;
        ggml_backend_cuda_context ctx{0, &as};
        std::vector<ggml_tensor> assigns(R), hcs(R);
        std::vector<ggml_tensor *> nodes(R);
        std::vector<char> host_buf(64);
        for (int i = 0; i < R; i++) {
            assigns[i].op_id = "ggml_internal_cache_assign";
            hcs[i].op_id = "ggml_internal_host_call";
            hcs[i].src[0] = &assigns[i];
            int64_t a0 = (intptr_t) host_buf.data();
            int64_t a1 = (intptr_t) &cb_a;
            int64_t a2 = (intptr_t) (0x10000 + i * 64);
            memcpy(&hcs[i].op_params[0], &a0, sizeof(a0));
            memcpy(&hcs[i].op_params[2], &a1, sizeof(a1));
            memcpy(&hcs[i].op_params[4], &a2, sizeof(a2));
            hcs[i].op_params[6] = T4X2_HOST_ARGS_DIRECT | 32;
            hcs[i].op_params[7] = 16;
            nodes[i] = &hcs[i];
        }
        ggml_cgraph g{R, nodes.data()};
        ggml_cuda_internal_t4x2_bind(ctx, &g);
        const int iters = 2000;
        auto t0 = clk::now();
        for (int it = 0; it < iters; it++) {
            ggml_cuda_internal_t4x2_bind(ctx, &g);
        }
        double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;
        double ns_node = us * 1000.0 / R;
        printf("BIND R=%%3d us=%%.2f ns_per_node=%%.1f\n", R, us, ns_node);
        if (R == 64) ns_per_node_64 = ns_node;
        if (R == 512) ns_per_node_512 = ns_node;
        as.t4x2_stop.store(true, std::memory_order_release);
        if (as.t4x2_worker.joinable()) as.t4x2_worker.join();
    }
    if (ns_per_node_512 > ns_per_node_64 * 2.5) {
        fprintf(stderr, "FAIL: non-O(1) scaling detected (R=64: %%.1f ns/node, R=512: %%.1f ns/node)\n",
                ns_per_node_64, ns_per_node_512);
        return 1;
    }

    // 3. Two-thread dispatch throughput + setenv deduplication + T4X2_HOST_CALL_ACTIVE.
    const int N = 200000;
    auto t0 = clk::now();
    std::thread t1([&]() {
        for (int i = 0; i < N; i++) {
            (void) t4x2_host_call_mode();
            t4x2_set_active_mode("memop_fused");
        }
    });
    std::thread t2([&]() {
        for (int i = 0; i < N; i++) {
            (void) t4x2_host_call_mode();
            t4x2_set_active_mode("memop_fused");
        }
    });
    t1.join();
    t2.join();
    double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    printf("DISPATCH_2T ms=%%.2f mops=%%.2f setenv_calls=%%d\n", ms, (2.0 * N) / (ms * 1000.0), g_setenv_calls.load());

    const char * active = getenv("T4X2_HOST_CALL_ACTIVE");
    if (active == nullptr || strcmp(active, "memop_fused") != 0) {
        fprintf(stderr, "FAIL: T4X2_HOST_CALL_ACTIVE=%%s, want memop_fused\n", active ? active : "<null>");
        return 1;
    }
    if (g_setenv_calls.load() != 1) {
        fprintf(stderr, "FAIL: expected exactly 1 setenv call in steady state, got %%d\n", g_setenv_calls.load());
        return 1;
    }

    char non_lit[] = "memop_fused";
    t4x2_set_active_mode(non_lit);
    if (g_setenv_calls.load() != 1) {
        fprintf(stderr, "FAIL: non-literal identical mode triggered extra setenv (%%d)\n", g_setenv_calls.load());
        return 1;
    }

    t4x2_set_active_mode("memop");
    active = getenv("T4X2_HOST_CALL_ACTIVE");
    if (active == nullptr || strcmp(active, "memop") != 0 || g_setenv_calls.load() != 2) {
        fprintf(stderr, "FAIL: mode change to memop failed (active=%%s calls=%%d)\n",
                active ? active : "<null>", g_setenv_calls.load());
        return 1;
    }

    char custom_buf[] = "custom_mode";
    t4x2_set_active_mode(custom_buf);
    memset(custom_buf, 'Z', sizeof(custom_buf) - 1);
    t4x2_set_active_mode("custom_mode");
    active = getenv("T4X2_HOST_CALL_ACTIVE");
    if (active == nullptr || strcmp(active, "custom_mode") != 0 || g_setenv_calls.load() != 3) {
        fprintf(stderr, "FAIL: non-literal custom mode failed (active=%%s calls=%%d)\n",
                active ? active : "<null>", g_setenv_calls.load());
        return 1;
    }

    return 0;
}
`, cuhMembers, modeAndReqHelpers, bindFunc)

	tmpDir := t.TempDir()
	srcPath := filepath.Join(tmpDir, "test_host_call.cpp")
	binPath := filepath.Join(tmpDir, "test_host_call")
	if err := os.WriteFile(srcPath, []byte(harness), 0o644); err != nil {
		t.Fatalf("write harness: %v", err)
	}

	compile := exec.Command("g++", "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", srcPath, "-o", binPath)
	if out, err := compile.CombinedOutput(); err != nil {
		t.Fatalf("g++ compile failed: %v\n%s", err, string(out))
	}

	run := exec.Command(binPath)
	var stdout, stderr bytes.Buffer
	run.Stdout = &stdout
	run.Stderr = &stderr
	if err := run.Run(); err != nil {
		t.Fatalf("harness failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	t.Logf("Benchmark output:\n%s", stdout.String())
}
