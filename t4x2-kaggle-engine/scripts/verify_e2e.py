#!/usr/bin/env python3
"""Kaggle 2xT4 E2E benchmark & parity runner for t4x2-kaggle-engine.

Persistent llama-server HTTP daemons (A/B), n>=3 interleaved A/B/A sweeps,
64-token greedy parity against oracles/*.json, --dump-layer parity diff checks,
structured T4X2_OBS_MOE step_profile JSONL (pp/tg) with honest roofline
utilization vs dual GDDR6 554.93 GB/s, sustained FP16 41.95 TFLOPS, and PCIe
Gen3 12.34 GB/s roofs, cgroup/nvidia-smi/ps/teardown gates, compact receipt.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = SCRIPT_DIR.parent
REPO_ROOT = ENGINE_DIR.parent
DEFAULT_ORACLE_DIR = ENGINE_DIR / "oracles"
DEFAULT_HW_CONFIG = REPO_ROOT / "configs" / "hardware" / "t4x2.json"
PHASE_PROFILES = ("phase2", "phase3")
IMPOSSIBLE_DIAGNOSES = ("underspecified", "missing-check", "model-ceiling")
LOCAL_BAR_MIB = 256.0
H2D_BW_BYTES_PER_SEC = 12.34e9
FULL_MAX_ABS_LOGP = 0.02
CAP_MAX_ABS_LOGP = 0.10
DUMP_REL_L2_LIMIT = 1e-2
DUMP_MAX_ABS_LIMIT_SPILLED = 5e-2
DUMP_MAX_ABS_LIMIT_RESIDENT = 1e-3
ROOF_DUAL_GDDR6_GB_S = 554.93
ROOF_DUAL_FP16_TFLOPS = 41.95
ROOF_PCIE_GEN3_GB_S = 12.34


class CompletionError(RuntimeError):
    pass


class BackendStartError(RuntimeError):
    pass


def fail(msg: str, code: int = 2) -> "NoReturn":
    print(f"verify_e2e: {msg}", file=sys.stderr)
    raise SystemExit(code)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="t4x2-kaggle-engine Kaggle 2xT4 E2E benchmark & parity harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--backend", default="", help="path to patched t4x2-llama-server (B/candidate)")
    p.add_argument("--backend-a", default="", help="path to A/reference llama-server (default: --backend)")
    p.add_argument("--t4x2-engine", default="", help="optional t4x2-engine binary for plan-only launch args")
    p.add_argument("--model", default="nemochonk", help="model arch or oracle model name")
    p.add_argument("--model-path", default="", help="GGUF model path")
    p.add_argument("--oracle", default="", help="explicit oracle JSON path")
    p.add_argument("--oracle-dir", default="", help="directory containing oracles/*.json")
    p.add_argument("--obs-dir", default="", help="telemetry/receipt directory (default: temp dir)")
    p.add_argument("--out", default="", help="JSON receipt output path (default: <obs-dir>/receipt.json)")
    p.add_argument("--mode", choices=["full", "cap"], default="full", help="parity reference tier")
    p.add_argument("--cap-vram-mib", type=int, default=0,
                   help="candidate cap VRAM MiB (0 with --mode cap selects 20000; --mode full uses 0)")
    p.add_argument("--ring-mib", type=int, default=1280, help="pinned staging ring MiB (<=3072)")
    p.add_argument("--phase-profile", choices=list(PHASE_PROFILES), default="phase3",
                   help="qualification profile for the 9-clause receipt predicate")
    p.add_argument("--t4x2-tp-cache", type=int, choices=[0, 1], default=1,
                   help="v1 TP=2 cache (default 1 for phase2/phase3; 0 = v0 -sm layer rollback)")
    p.add_argument("--hardware-config", default="",
                   help="path to configs/hardware/t4x2.json (default: repo configs/hardware/t4x2.json)")
    p.add_argument("--p2p", choices=["auto", "on", "off"], default="auto", help="P2P transport mode")
    p.add_argument("--repeats", type=int, default=3, help="interleaved A/B/A repeat count (must be >=3)")
    p.add_argument("--pp-lengths", type=int, nargs="+", default=[256, 1024], help="pp M lengths")
    p.add_argument("--tg-tokens", type=int, nargs="+", default=[64, 256], help="tg generation lengths")
    p.add_argument("--dump-layer", default="", help="candidate layer dump file/dir")
    p.add_argument("--dump-layer-ref", default="", help="reference layer dump file/dir for parity diff")
    p.add_argument("--active-bytes-gb-per-token", type=float, default=0.0,
                   help="override active GB/token for GDDR6 roof utilization")
    p.add_argument("--flops-per-token", type=float, default=0.0,
                   help="override FLOPs/token for FP16 roof utilization")
    p.add_argument("--moe-cache-mib", type=int, default=0, help="override computed --moe-cache-size MiB")
    p.add_argument("--split-mode", choices=["auto", "tensor", "layer"], default="auto")
    p.add_argument("--backend-arg", action="append", default=[], help="extra backend argv (repeatable)")
    p.add_argument("--host", default="127.0.0.1", help="llama-server bind host")
    p.add_argument("--startup-timeout", type=float, default=900.0, help="server /health wait seconds")
    p.add_argument("--timeout", type=float, default=900.0, help="per-request timeout seconds")
    p.add_argument("--allow-no-gpu", action="store_true", help="skip nvidia-smi requirement (local dry runs)")
    p.add_argument("--dry-run", action="store_true", help="validate config/oracle and emit receipt without spawning")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.repeats < 3:
        fail(f"--repeats must be >= 3 for interleaved A/B/A (got {args.repeats})")
    if args.ring_mib <= 0 or args.ring_mib > 3072:
        fail(f"--ring-mib must be in 1..3072 (got {args.ring_mib})")
    if args.cap_vram_mib < 0 or args.cap_vram_mib > 30720:
        fail(f"--cap-vram-mib invalid: {args.cap_vram_mib}")
    if args.phase_profile in PHASE_PROFILES and args.t4x2_tp_cache != 1:
        fail("--phase-profile phase2|phase3 requires --t4x2-tp-cache 1 "
             "(never -sm layer for phase2/phase3)")
    if args.dry_run:
        args.allow_no_gpu = True
    if not args.backend_a:
        args.backend_a = args.backend
    return args


def find_oracle(args) -> dict:
    candidates = []
    if args.oracle:
        candidates = [Path(args.oracle)]
    else:
        dirs = []
        if args.oracle_dir:
            dirs.append(Path(args.oracle_dir))
        dirs.extend([DEFAULT_ORACLE_DIR, Path("t4x2-kaggle-engine/oracles"), Path("oracles")])
        seen = set()
        for d in dirs:
            if not d.is_dir() or str(d.resolve()) in seen:
                continue
            seen.add(str(d.resolve()))
            candidates.extend(sorted(d.glob("*.json")))
    if not candidates:
        fail("no oracle JSON files found (set --oracle or --oracle-dir)")
    q = args.model.lower().strip()
    best = None
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            fail(f"cannot parse oracle {path}: {exc}")
        fields = [
            str(data.get("architecture", "")),
            str(data.get("model", "")),
            str(data.get("model_filename", "")),
            Path(str(data.get("model_filename", ""))).stem,
            path.stem,
        ]
        low = [f.lower() for f in fields]
        exact = q in low or q == Path(str(data.get("model_filename", ""))).stem.lower()
        partial = any(q and q in f for f in low)
        if exact:
            return {"path": str(path), "data": data}
        if partial and best is None:
            best = {"path": str(path), "data": data}
    if best:
        return best
    fail(f"no oracle matches --model '{args.model}' in {[str(p) for p in candidates]}")


def pick_baseline(oracle: dict, mode: str) -> tuple[str, dict]:
    data = oracle["data"]
    order = (("baseline_20gib_cap_40pct_spill", "baseline_cpu_spillover", "baseline_full_vram")
             if mode == "cap" else
             ("baseline_full_vram", "baseline_cpu_spillover", "baseline_20gib_cap_40pct_spill"))
    for key in order:
        if isinstance(data.get(key), dict) and data[key].get("prompts"):
            return key, data[key]
    fail(f"oracle {oracle['path']} has no prompts baseline")


def run_cmd(cmd, timeout=10.0):
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return cp.returncode, cp.stdout, cp.stderr
    except FileNotFoundError:
        return 127, "", "not found"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:
        return 1, "", str(exc)


# ---------------- cgroup / nvidia-smi / ps probes ----------------
def _resolve_cgroup_dir() -> Path:
    root = Path("/sys/fs/cgroup")
    if (root / "memory.current").exists() or (root / "memory.events").exists():
        return root
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                cur = root / parts[2].strip().lstrip("/")
                while True:
                    if (cur / "memory.current").exists() or (cur / "memory.events").exists():
                        return cur
                    if cur == root or cur.parent == cur:
                        break
                    cur = cur.parent
    except Exception:
        pass
    return root


def read_cgroup() -> dict:
    out = {"available": False, "memory_current": None, "memory_peak": None, "memory_max": None,
           "events": {}, "oom_kill": None}
    base = _resolve_cgroup_dir()
    out["path"] = str(base)
    for key, fname in (("memory_current", "memory.current"), ("memory_peak", "memory.peak"),
                       ("memory_max", "memory.max")):
        p = base / fname
        if p.exists():
            try:
                txt = p.read_text().strip()
                out[key] = None if txt == "max" else int(txt)
                out["available"] = True
            except Exception:
                pass
    stat = base / "memory.stat"
    if stat.exists():
        try:
            stats = {}
            for line in stat.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    stats[parts[0]] = int(parts[1])
            out["anon"] = stats.get("anon")
            out["file"] = stats.get("file")
            out["memory_stat"] = stats
            if stats:
                out["available"] = True
        except Exception:
            pass
    ev = base / "memory.events"
    if ev.exists():
        try:
            events = {}
            for line in ev.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    events[parts[0]] = int(parts[1])
            out["events"] = events
            out["oom_kill"] = events.get("oom_kill", 0)
            out["available"] = True
        except Exception:
            pass
    return out


class GpuMonitor:
    def __init__(self, allow_no_gpu: bool = False):
        self.allow_no_gpu = allow_no_gpu
        self.available = shutil.which("nvidia-smi") is not None
        self.peak_mib = {}
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

    def query(self) -> dict:
        if not self.available:
            return {}
        rc, out, _ = run_cmd(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            timeout=10.0)
        if rc != 0:
            return {}
        res = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                res[int(parts[0])] = {"used_mib": float(parts[1]), "total_mib": float(parts[2])}
            except ValueError:
                continue
        return res

    def _loop(self):
        while not self._stop.is_set():
            snap = self.query()
            with self._lock:
                if snap:
                    self.samples += 1
                    for idx, row in snap.items():
                        self.peak_mib[idx] = max(self.peak_mib.get(idx, 0.0), row["used_mib"])
            self._stop.wait(0.05)

    def start(self):
        if not self.available:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None


def ps_clean_check(backend: str) -> dict:
    rc, out, _ = run_cmd(["ps", "-eo", "pid=,comm=,args="], timeout=10.0)
    if rc != 0:
        return {"available": False, "offenders": [], "clean": False}
    markers = {"t4x2-engine", "t4x2-llama-server", "llama-server", "dmon"}
    if backend:
        markers.add(Path(backend).name)
    me = os.getpid()
    offenders = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == me:
            continue
        comm = parts[1]
        args_line = parts[2] if len(parts) > 2 else ""
        if comm in ("ps", "bash", "sh", "python3", "python"):
            continue
        if comm in markers or any(m in args_line.split() for m in markers if m.startswith("llama") or m.startswith("t4x2")):
            offenders.append({"pid": pid, "comm": comm, "args": args_line[:160]})
    return {"available": True, "offenders": offenders, "clean": len(offenders) == 0}


# ---------------- persistent HTTP llama-server client ----------------
def pick_free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind((host, 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_health(base_url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except Exception:
        return False


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise CompletionError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except Exception as exc:
        raise CompletionError(f"request failed {url}: {exc}") from exc
    try:
        body = json.loads(raw)
    except Exception as exc:
        raise CompletionError(f"invalid JSON from {url}: {raw[:200]}") from exc
    if not isinstance(body, dict):
        raise CompletionError("completion response is not a JSON object")
    return body


def _chosen_logprob(item: dict, idx: int) -> float:
    """Extract the chosen-token logprob across llama-server /completion JSON shapes.

    llama-server 7635c1fd emits item['logprob'] and item['top_logprobs'][0]['logprob'];
    older builds emit item['probs'][0]['logprob']. Validate numerically rather than
    assuming any single key exists.
    """
    prefix = f"completion_probabilities[{idx}]"
    candidates = []
    if "logprob" in item:
        candidates.append((f"{prefix}.logprob", item["logprob"]))
    top = item.get("top_logprobs")
    if isinstance(top, list) and top and isinstance(top[0], dict):
        candidates.append((f"{prefix}.top_logprobs[0].logprob", top[0].get("logprob")))
    probs = item.get("probs")
    if isinstance(probs, list) and probs and isinstance(probs[0], dict):
        candidates.append((f"{prefix}.probs[0].logprob", probs[0].get("logprob")))
    for label, lp in candidates:
        if isinstance(lp, (int, float)) and not isinstance(lp, bool) and math.isfinite(float(lp)):
            return float(lp)
    raise CompletionError(f"{prefix} logprob missing (checked logprob, top_logprobs[0].logprob, probs[0].logprob)")


def parse_completion_response(body: dict) -> dict:
    if not isinstance(body, dict):
        raise CompletionError("completion response is not a JSON object")
    timings = body.get("timings")
    if not isinstance(timings, dict):
        raise CompletionError("missing timings object in /completion response")
    required = ("prompt_per_second", "predicted_per_second", "prompt_ms", "predicted_ms")
    out_timings = {}
    for key in required:
        v = timings.get(key)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise CompletionError(f"missing/invalid timings.{key} in /completion response")
        out_timings[key] = float(v)
    cp = body.get("completion_probabilities")
    if not isinstance(cp, list) or not cp:
        raise CompletionError("missing completion_probabilities in /completion response")
    cp_ids = []
    chosen = []
    margins = []
    for idx, item in enumerate(cp):
        if not isinstance(item, dict):
            raise CompletionError(f"completion_probabilities[{idx}] is not an object")
        lp = _chosen_logprob(item, idx)
        tid = item.get("id")
        if not isinstance(tid, int) or isinstance(tid, bool):
            raise CompletionError(f"completion_probabilities[{idx}].id missing")
        cp_ids.append(int(tid))
        chosen.append(float(lp))
        # top1-top2 margin for the governing-parity tie rule (None when only top-1 was emitted)
        margin = None
        second = None
        top = item.get("top_logprobs")
        if isinstance(top, list) and len(top) > 1 and isinstance(top[1], dict):
            second = top[1].get("logprob")
        if second is None:
            probs = item.get("probs")
            if isinstance(probs, list) and len(probs) > 1 and isinstance(probs[1], dict):
                second = probs[1].get("logprob")
        if isinstance(second, (int, float)) and not isinstance(second, bool) and math.isfinite(float(second)):
            margin = float(lp) - float(second)
        margins.append(margin)
    if "tokens" in body and body["tokens"] is not None:
        tokens_raw = body["tokens"]
        if not isinstance(tokens_raw, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens_raw):
            raise CompletionError("invalid tokens array in /completion response")
        tokens = [int(t) for t in tokens_raw]
    else:
        tokens = cp_ids
    if not tokens:
        raise CompletionError("empty tokens in /completion response")
    for opt_key in ("prompt_n", "predicted_n"):
        v = timings.get(opt_key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out_timings[opt_key] = float(v)
    return {"tokens": tokens, "chosen_logprobs": chosen, "margins": margins,
            "timings": out_timings,
            "completion_probabilities_len": len(cp), "tokens_len": len(tokens)}


def http_completion(base_url: str, prompt: str, n_predict: int, seed: int = 42,
                    timeout: float = 900.0) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": 0,
        "top_k": 1,
        "seed": int(seed),
        "n_probs": 2,
        "cache_prompt": False,
    }
    body = _post_json(base_url.rstrip("/") + "/completion", payload, timeout)
    return parse_completion_response(body)


def backend_env(args, launch: dict, cap_mib: int, obs_subdir: str) -> dict:
    # Single source of truth: t4x2-engine --plan-only env (via launch). No harness
    # overrides here (no forced T4X2_DONTNEED / ring / VRAM-cap / spill defaults).
    env = os.environ.copy()
    env.update({k: str(v) for k, v in launch.get("env", {}).items()})
    env["T4X2_OBS_DIR"] = obs_subdir
    env["T4X2_OBS_LEVEL"] = "step"
    if int(getattr(args, "t4x2_tp_cache", 1) or 0) == 1:
        # CUDA graphs must stay enabled on the tp-cache path: unset, never =0.
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
        env["T4X2_TP_CACHE"] = "1"
    return env


class BackendDaemon:
    """One persistent llama-server daemon driven over HTTP /health + /completion."""

    def __init__(self, name: str, backend: str, launch: dict, cap_mib: int, args,
                 obs_subdir: str, port: int | None = None):
        self.name = name
        self.backend = backend
        self.launch = launch
        self.cap_mib = cap_mib
        self.args = args
        self.obs_subdir = obs_subdir
        self.port = int(port) if port else pick_free_port(args.host)
        self.base_url = f"http://{args.host}:{self.port}"
        self.proc = None
        self.log_path = Path(obs_subdir) / "server.log"
        self._log_fh = None
        self.log_text = ""
        self.parsed = None
        self._shutdown_done = False

    def start(self):
        os.makedirs(self.obs_subdir, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.backend] + list(self.launch.get("launch_args", []))
        cmd += ["--host", self.args.host, "--port", str(self.port)]
        cmd += list(getattr(self.args, "backend_arg", []) or [])
        # Never pass CLI prompt/generation flags to the HTTP daemon.
        for forbidden in ("-p", "--prompt", "-n", "--n-predict"):
            if forbidden in cmd:
                raise BackendStartError(f"refusing to pass CLI {forbidden} to llama-server HTTP daemon")
        self._log_fh = open(self.log_path, "wb")
        env = backend_env(self.args, self.launch, self.cap_mib, self.obs_subdir)
        self.proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, env=env,
                                     stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + float(getattr(self.args, "startup_timeout", 900.0))
        while time.monotonic() < deadline:
            if http_health(self.base_url, timeout=1.0):
                return
            rc = self.proc.poll()
            if rc is not None:
                self._close_log()
                tail = self.log_text[-600:]
                raise BackendStartError(f"backend {self.name} exited rc={rc} during startup: {tail}")
            time.sleep(0.1)
        self.terminate_now()
        raise BackendStartError(f"backend {self.name} /health timed out after startup_timeout")

    def _close_log(self):
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
        try:
            self.log_text = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
        except Exception:
            self.log_text = ""

    def terminate_now(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self._close_log()

    def complete(self, prompt: str, n_predict: int) -> dict:
        return http_completion(self.base_url, prompt, n_predict, seed=42,
                               timeout=float(getattr(self.args, "timeout", 900.0)))

    def shutdown(self) -> dict:
        if self._shutdown_done:
            return self.parsed or parse_backend_output(self.log_text)
        self._shutdown_done = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()  # SIGTERM flushes T4X2_OBS_MOE on teardown
            except Exception:
                pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    self.proc.kill()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        self._close_log()
        self.parsed = parse_backend_output(self.log_text)
        return self.parsed


# ---------------- backend output / T4X2_OBS_MOE parsing ----------------
_JSON_DECODER = json.JSONDecoder()
_TIMING_PP = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens.*?([0-9.]+)\s*tokens per second")
_TIMING_TG = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*runs.*?([0-9.]+)\s*tokens per second")
_TOKEN_LINE = re.compile(r"T4X2_TOKEN\s+(\{.*\}|id\s*=\s*(\d+).*?logprob\s*=\s*([-+0-9.eE]+))")


def _decode_obj_at(text: str, start: int):
    try:
        obj, _ = _JSON_DECODER.raw_decode(text, start)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def parse_moe_line(line: str):
    if "T4X2_OBS_MOE" not in line:
        return None
    phase = None
    if "T4X2_OBS_MOE_PP" in line:
        phase = "pp"
    elif "T4X2_OBS_MOE_TG" in line:
        phase = "tg"
    marker = line.find("T4X2_OBS_MOE")
    brace = line.find("{", marker + len("T4X2_OBS_MOE"))
    if brace < 0:
        return None
    obj = _decode_obj_at(line, brace)
    if obj is None:
        return None
    explicit_phase = obj.get("phase")
    if isinstance(explicit_phase, str) and explicit_phase.lower() in ("pp", "prefill", "tg", "decode"):
        phase = "pp" if explicit_phase.lower() in ("pp", "prefill") else "tg"
    if phase:
        obj["phase"] = phase
    return obj


def parse_backend_output(text: str) -> dict:
    parsed = {
        "generated_token_ids": [],
        "chosen_logprobs": [],
        "pp_tok_s": None,
        "tg_tok_s": None,
        "prompt_ms": None,
        "predicted_ms": None,
        "prompt_token_count": None,
        "generated_token_count": None,
        "moe": [],
        "dump_layers": [],
        "timings": [],
    }
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "T4X2_OBS_MOE" in line:
            obj = parse_moe_line(line)
            if obj is not None:
                parsed["moe"].append(obj)
        for marker in ("T4X2_LAYER_TAP", "T4X2_CB_EVAL", "T4X2_LAYER_DUMP"):
            if marker in line:
                brace = line.find("{", line.find(marker))
                if brace >= 0:
                    obj = _decode_obj_at(line, brace)
                    if obj is not None:
                        parsed["dump_layers"].append(obj)
                break
        if "T4X2_PARITY_JSON" in line or "T4X2_TOKENS" in line or "T4X2_STEP_JSON" in line:
            brace = line.find("{")
            if brace >= 0:
                obj = _decode_obj_at(line, brace)
                if obj is not None:
                    for k in ("generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s",
                              "prompt_ms", "predicted_ms", "prompt_token_count", "generated_token_count"):
                        if k in obj:
                            parsed[k] = obj[k]
        m = _TIMING_PP.search(line)
        if m:
            parsed["prompt_ms"] = float(m.group(1))
            parsed["prompt_token_count"] = int(m.group(2))
            parsed["pp_tok_s"] = float(m.group(3))
        m = _TIMING_TG.search(line)
        if m:
            parsed["predicted_ms"] = float(m.group(1))
            parsed["generated_token_count"] = int(m.group(2))
            parsed["tg_tok_s"] = float(m.group(3))
        m = _TOKEN_LINE.search(line)
        if m:
            try:
                if m.group(1).startswith("{"):
                    obj = json.loads(m.group(1))
                    tid = int(obj.get("id", obj.get("token_id")))
                    lp = float(obj.get("logprob", obj.get("chosen_logprob", 0.0)))
                else:
                    tid = int(m.group(2))
                    lp = float(m.group(3))
                parsed["generated_token_ids"].append(tid)
                parsed["chosen_logprobs"].append(lp)
            except Exception:
                pass
        if line.startswith("{") and "generated_token_ids" in line:
            obj = _decode_obj_at(line, 0)
            if obj is not None:
                for k in ("generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s",
                          "prompt_ms", "predicted_ms"):
                    if k in obj:
                        parsed[k] = obj[k]
    return parsed


def load_model_physics(args, oracle: dict) -> dict:
    arch = str(oracle["data"].get("architecture", ""))
    active = float(getattr(args, "active_bytes_gb_per_token", 0.0) or 0.0)
    flops = float(getattr(args, "flops_per_token", 0.0) or 0.0)
    source = "cli" if (active > 0 or flops > 0) else "none"
    data = oracle["data"]
    if active <= 0:
        for key in ("active_bytes_gb_per_token",):
            v = data.get(key)
            if isinstance(v, (int, float)) and v > 0:
                active = float(v)
                source = f"oracle.{key}"
                break
    if active <= 0 and isinstance(data.get("active_bytes_per_tok"), (int, float)) and data["active_bytes_per_tok"] > 0:
        active = float(data["active_bytes_per_tok"]) / 1e9
        source = "oracle.active_bytes_per_tok"
    if flops <= 0 and isinstance(data.get("active_gflops_per_tok"), (int, float)) and data["active_gflops_per_tok"] > 0:
        flops = float(data["active_gflops_per_tok"]) * 1e9
        source = "oracle.active_gflops_per_tok"
    if active <= 0 or flops <= 0:
        for cfg in sorted(glob.glob(str(REPO_ROOT / "configs" / "models" / "*.json"))):
            try:
                c = json.loads(Path(cfg).read_text(encoding="utf-8"))
            except Exception:
                continue
            def _norm(s: str) -> str:
                return re.sub(r"[^a-z0-9]+", "", str(s).lower())
            hay = _norm(" ".join(str(c.get(k, "")) for k in ("id", "display_name", "served_model_id")))
            names = [data.get("model", ""), data.get("model_filename", ""),
                     Path(str(data.get("model_filename", ""))).stem,
                     arch, getattr(args, "model", "")]
            names = [_norm(n) for n in names]
            if not any(n and (n in hay or hay in n) for n in names if n):
                continue
            if active <= 0 and isinstance(c.get("active_bytes_per_tok"), (int, float)) and c["active_bytes_per_tok"] > 0:
                active = float(c["active_bytes_per_tok"]) / 1e9
                source = f"configs.models.{Path(cfg).name}"
            if flops <= 0 and isinstance(c.get("active_gflops_per_tok"), (int, float)) and c["active_gflops_per_tok"] > 0:
                flops = float(c["active_gflops_per_tok"]) * 1e9
                source = f"configs.models.{Path(cfg).name}"
            break
    return {
        "active_bytes_gb_per_token": active if active > 0 else None,
        "flops_per_token": flops if flops > 0 else None,
        "source": source,
    }


def _first_int(raw: dict, keys: tuple) -> int | None:
    for key in keys:
        val = raw.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            return int(val)
    return None


def normalize_moe_record(raw: dict) -> dict:
    hit_count = _first_int(raw, ("global_hits", "global_hit_count", "hit_count"))
    if hit_count is None:
        hit_count = ((_first_int(raw, ("tg_hits", "hits")) or 0)
                     + (_first_int(raw, ("pp_hits",)) or 0))
    hit_bytes_raw = _first_int(raw, ("global_hit_bytes", "hit_bytes"))
    miss_bytes = _first_int(raw, ("h2d_miss_bytes", "miss_bytes"))
    if miss_bytes is None:
        miss_bytes = ((_first_int(raw, ("tg_miss_bytes",)) or 0)
                      + (_first_int(raw, ("pp_miss_bytes",)) or 0)
                      + (_first_int(raw, ("sched_copy_miss_bytes",)) or 0))
    reported_pct_bytes = raw.get("global_hit_pct_bytes")
    per_gpu = raw.get("per_gpu_hit_pct", [0.0, 0.0])
    if not isinstance(per_gpu, list):
        per_gpu = [0.0, 0.0]
    try:
        per_gpu = [float(x) for x in per_gpu]
    except (TypeError, ValueError):
        per_gpu = [0.0, 0.0]
    if len(per_gpu) < 2:
        per_gpu = per_gpu + [0.0] * (2 - len(per_gpu))
    if hit_bytes_raw is not None:
        hit_bytes = int(hit_bytes_raw)
        total_bytes = hit_bytes + miss_bytes
        if total_bytes > 0:
            hit_pct_bytes = 100.0 * float(hit_bytes) / float(total_bytes)
            hit_pct_bytes_method = "computed_hit_over_total_bytes"
        elif isinstance(reported_pct_bytes, (int, float)):
            hit_pct_bytes = float(reported_pct_bytes)
            hit_pct_bytes_method = "reported"
        else:
            hit_pct_bytes = 0.0
            hit_pct_bytes_method = "zero_bytes"
    elif isinstance(reported_pct_bytes, (int, float)):
        hit_pct_bytes = float(reported_pct_bytes)
        hit_pct_bytes_method = "reported"
        if miss_bytes > 0 and 0.0 < hit_pct_bytes < 100.0:
            hit_bytes = int(round(float(miss_bytes) * hit_pct_bytes / (100.0 - hit_pct_bytes)))
        elif hit_pct_bytes >= 100.0:
            hit_bytes = miss_bytes
        else:
            hit_bytes = 0
    else:
        hit_bytes = 0
        hit_pct_bytes = 0.0
        hit_pct_bytes_method = "zero_bytes"
    miss_count_hint = _first_int(raw, ("global_misses", "global_miss_count", "misses", "miss_count"))
    if isinstance(raw.get("global_hit_pct_count"), (int, float)) and not isinstance(raw.get("global_hit_pct_count"), bool):
        hit_pct_count = float(raw["global_hit_pct_count"])
        count_method = "reported"
    elif isinstance(raw.get("global_access_count"), (int, float)) and raw["global_access_count"] > 0:
        hit_pct_count = 100.0 * float(hit_count) / float(raw["global_access_count"])
        count_method = "reported_access_count"
    elif miss_count_hint is not None:
        total_count = hit_count + miss_count_hint
        hit_pct_count = 100.0 * float(hit_count) / float(total_count) if total_count > 0 else 0.0
        count_method = "hit_count_over_hit_plus_miss_count"
    elif hit_count <= 0:
        hit_pct_count = 0.0
        count_method = "zero_hits"
    elif miss_bytes <= 0:
        hit_pct_count = 100.0
        count_method = "zero_miss_bytes"
    elif hit_bytes > 0:
        avg_hit_bytes = float(hit_bytes) / float(hit_count)
        miss_est = int(round(float(miss_bytes) / avg_hit_bytes))
        total_count = hit_count + max(0, miss_est)
        hit_pct_count = 100.0 * float(hit_count) / float(total_count) if total_count > 0 else 0.0
        count_method = "estimated_from_avg_hit_bytes"
    else:
        hit_pct_count = 0.0
        count_method = "unavailable"
    derived_misses = (int(round(float(miss_bytes) / (float(hit_bytes) / hit_count)))
                      if hit_count > 0 and hit_bytes > 0 else None)
    global_misses = miss_count_hint if miss_count_hint is not None else derived_misses
    exposed = float(raw.get("exposed_pcie_h2d_ms", raw.get("exposed_h2d_ms", 0.0)) or 0.0)
    nominal_ms = float(miss_bytes) / H2D_BW_BYTES_PER_SEC * 1000.0
    hidden_est = max(0.0, nominal_ms - exposed)
    out = {
        "global_hit_pct_count": hit_pct_count,
        "global_hit_pct_count_method": count_method,
        "global_hit_pct_bytes": hit_pct_bytes,
        "global_hit_pct_bytes_method": hit_pct_bytes_method,
        "global_hits": hit_count,
        "global_misses": global_misses,
        "global_hit_count": hit_count,
        "global_hit_bytes": hit_bytes,
        "miss_count_est": global_misses,
        "tg_hits": _first_int(raw, ("tg_hits", "hits")) or 0,
        "hits": _first_int(raw, ("hits", "tg_hits")) or 0,
        "tg_misses": _first_int(raw, ("tg_misses", "misses")) or 0,
        "misses": _first_int(raw, ("misses", "tg_misses")) or 0,
        "tg_miss_bytes": _first_int(raw, ("tg_miss_bytes",)) or 0,
        "pp_hits": _first_int(raw, ("pp_hits",)) or 0,
        "pp_misses": _first_int(raw, ("pp_misses",)) or 0,
        "pp_miss_bytes": _first_int(raw, ("pp_miss_bytes",)) or 0,
        "cpu_experts": _first_int(raw, ("cpu_experts",)) or 0,
        "sched_copy_misses": _first_int(raw, ("sched_copy_misses",)),
        "sched_copy_miss_bytes": _first_int(raw, ("sched_copy_miss_bytes",)),
        "sync_counter": _first_int(raw, ("sync_counter",)),
        "graph_recapture_count": _first_int(raw, ("graph_recapture_count",)),
        "spilled_expert_cpu_fallback_count": _first_int(
            raw, ("spilled_expert_cpu_fallback_count", "cpu_experts")),
        "hot_eviction_on_miss_count": _first_int(raw, ("hot_eviction_on_miss_count",)),
        "gguf_fd_closed": raw.get("gguf_fd_closed") if isinstance(raw.get("gguf_fd_closed"), bool) else None,
        "gguf_post_boot_read_bytes": _first_int(raw, ("gguf_post_boot_read_bytes",)),
        "pinned_mib": float(raw["pinned_mib"]) if isinstance(raw.get("pinned_mib"), (int, float)) else None,
        "cold_pool_mib": float(raw["cold_pool_mib"]) if isinstance(raw.get("cold_pool_mib"), (int, float)) else None,
        "hot_bank_mib": float(raw["hot_bank_mib"]) if isinstance(raw.get("hot_bank_mib"), (int, float)) else None,
        "meta_split1_syncs": _first_int(raw, ("meta_split1_syncs",)),
        "host_call_overhead_pct": (float(raw["host_call_overhead_pct"])
                                  if isinstance(raw.get("host_call_overhead_pct"), (int, float)) else None),
        "host_call_us_per_layer": (float(raw["host_call_us_per_layer"])
                                   if isinstance(raw.get("host_call_us_per_layer"), (int, float)) else None),
        "per_gpu_hit_pct": per_gpu,
        "local_per_gpu_hit_pct": per_gpu,
        "h2d_miss_bytes": miss_bytes,
        "exposed_h2d_ms": exposed,
        "exposed_h2d_ms_present": isinstance(raw.get("exposed_h2d_ms"), (int, float)),
        "exposed_pcie_h2d_ms": exposed,
        "nominal_h2d_ms_at_roof": nominal_ms,
        "hidden_h2d_estimate_ms": hidden_est,
    }
    return out


def compute_roofline_metrics(phase: str, tok_s=None, active_bytes_gb_per_token=None,
                             flops_per_token=None, h2d_miss_bytes=0,
                             exposed_pcie_h2d_ms=0.0, elapsed_s=None) -> dict:
    out = {
        "phase": phase,
        "roofs": {
            "dual_gddr6_gb_s": ROOF_DUAL_GDDR6_GB_S,
            "dual_fp16_tflops": ROOF_DUAL_FP16_TFLOPS,
            "pcie_gen3_gb_s": ROOF_PCIE_GEN3_GB_S,
        },
        "tok_s": float(tok_s) if isinstance(tok_s, (int, float)) else None,
        "active_bytes_gb_per_token": active_bytes_gb_per_token,
        "flops_per_token": flops_per_token,
        "achieved_bw_gb_s": None,
        "gddr6_dual_utilization_pct": None,
        "achieved_tflops": None,
        "fp16_dual_utilization_pct": None,
        "pcie_effective_gb_s": None,
        "pcie_gen3_utilization_pct": None,
        "pcie_utilization_method": None,
        "h2d_nominal_ms_at_roof": None,
        "h2d_hidden_estimate_ms": None,
        "h2d_exposed_fraction_of_nominal_pct": None,
    }
    if isinstance(tok_s, (int, float)) and math.isfinite(float(tok_s)):
        ts = float(tok_s)
        if active_bytes_gb_per_token and active_bytes_gb_per_token > 0:
            bw = float(active_bytes_gb_per_token) * ts
            out["achieved_bw_gb_s"] = bw
            out["gddr6_dual_utilization_pct"] = 100.0 * bw / ROOF_DUAL_GDDR6_GB_S
        if flops_per_token and flops_per_token > 0:
            tflops = float(flops_per_token) * ts / 1e12
            out["achieved_tflops"] = tflops
            out["fp16_dual_utilization_pct"] = 100.0 * tflops / ROOF_DUAL_FP16_TFLOPS
    miss = max(0, int(h2d_miss_bytes or 0))
    exposed = max(0.0, float(exposed_pcie_h2d_ms or 0.0))
    nominal_ms = float(miss) / H2D_BW_BYTES_PER_SEC * 1000.0
    out["h2d_nominal_ms_at_roof"] = nominal_ms
    out["h2d_hidden_estimate_ms"] = max(0.0, nominal_ms - exposed)
    if nominal_ms > 0:
        out["h2d_exposed_fraction_of_nominal_pct"] = 100.0 * exposed / nominal_ms
    if miss > 0:
        if isinstance(elapsed_s, (int, float)) and elapsed_s > 0:
            eff = float(miss) / float(elapsed_s) / 1e9
            out["pcie_effective_gb_s"] = eff
            out["pcie_gen3_utilization_pct"] = 100.0 * eff / ROOF_PCIE_GEN3_GB_S
            out["pcie_utilization_method"] = "wall_elapsed"
        elif exposed > 0:
            eff = float(miss) / (exposed / 1000.0) / 1e9
            out["pcie_effective_gb_s"] = eff
            out["pcie_gen3_utilization_pct"] = 100.0 * eff / ROOF_PCIE_GEN3_GB_S
            out["pcie_utilization_method"] = "exposed_window"
    return out


def build_step_profile(phase: str, moe_line: dict | None, tok_s=None, elapsed_s=None,
                       physics: dict | None = None, source: str | None = None) -> dict:
    physics = physics or {}
    rec = {
        "event": "step_profile",
        "schema": "t4x2_step_profile_v1",
        "phase": phase,
        "source": source or "verify_e2e",
        "tok_s": float(tok_s) if isinstance(tok_s, (int, float)) else None,
        "moe_telemetry_present": moe_line is not None,
        "global_hit_pct_count": None,
        "global_hit_pct_count_method": "unavailable",
        "global_hit_pct_bytes": None,
        "per_gpu_hit_pct": None,
        "h2d_miss_bytes": None,
        "exposed_pcie_h2d_ms": None,
        "hidden_h2d_estimate_ms": None,
    }
    miss = 0
    exposed = 0.0
    if moe_line is not None:
        norm = normalize_moe_record(moe_line)
        rec.update(norm)
        miss = norm["h2d_miss_bytes"]
        exposed = norm["exposed_pcie_h2d_ms"]
    rec["roofline"] = compute_roofline_metrics(
        phase, tok_s=rec["tok_s"],
        active_bytes_gb_per_token=physics.get("active_bytes_gb_per_token"),
        flops_per_token=physics.get("flops_per_token"),
        h2d_miss_bytes=miss, exposed_pcie_h2d_ms=exposed, elapsed_s=elapsed_s)
    rec["model_physics"] = physics
    return rec


def build_step_profiles(moe_lines: list, phase_tok_s: dict, physics: dict | None = None,
                        phase_elapsed_s: dict | None = None,
                        source: str | None = None) -> list:
    physics = physics or {}
    phase_elapsed_s = phase_elapsed_s or {}
    explicit = {"pp": [], "tg": []}
    unphased = []
    for obj in moe_lines or []:
        if not isinstance(obj, dict):
            continue
        ph = str(obj.get("phase", "")).lower()
        if ph in ("pp", "prefill"):
            explicit["pp"].append(obj)
        elif ph in ("tg", "decode"):
            explicit["tg"].append(obj)
        else:
            unphased.append(obj)
    records = []
    for ph in ("pp", "tg"):
        line = explicit[ph][-1] if explicit[ph] else (unphased[-1] if unphased else None)
        if line is None and phase_tok_s.get(ph) is None and ph not in explicit:
            continue
        records.append(build_step_profile(ph, line, tok_s=phase_tok_s.get(ph),
                                          elapsed_s=phase_elapsed_s.get(ph),
                                          physics=physics, source=source))
    return records


def write_step_profiles(obs_dir: str, records: list) -> str:
    os.makedirs(obs_dir, exist_ok=True)
    path = Path(obs_dir) / "step_profiles.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
    return str(path)


# ---------------- dump-layer / cb_eval tensor-parity parser ----------------
def _as_values(obj: dict):
    for key in ("values", "tensor", "data"):
        v = obj.get(key)
        if isinstance(v, list):
            try:
                return [float(x) for x in v]
            except (TypeError, ValueError):
                return None
    return None


def _tensor_stats(values: list) -> dict:
    nan_count = sum(1 for x in values if math.isnan(x))
    inf_count = sum(1 for x in values if math.isinf(x))
    finite = [abs(x) for x in values if math.isfinite(x)]
    l2 = math.sqrt(sum(x * x for x in values if math.isfinite(x)))
    return {"nan_count": nan_count, "inf_count": inf_count,
            "l2": l2, "max_abs": max(finite) if finite else 0.0}


def _diff_metrics(actual: list, reference: list) -> dict:
    nan_count = sum(1 for x in actual if math.isnan(x)) + sum(1 for x in reference if math.isnan(x))
    inf_count = sum(1 for x in actual if math.isinf(x)) + sum(1 for x in reference if math.isinf(x))
    if len(actual) != len(reference):
        return {"error": f"tensor length mismatch {len(actual)} != {len(reference)}",
                "nan_count": nan_count, "inf_count": inf_count}
    ref_sq = sum(r * r for r in reference)
    ref_l2 = math.sqrt(ref_sq)
    diff_sq = 0.0
    max_abs_diff = 0.0
    for a, r in zip(actual, reference):
        if not (math.isfinite(a) and math.isfinite(r)):
            continue
        d = a - r
        diff_sq += d * d
        max_abs_diff = max(max_abs_diff, abs(d))
    diff_l2 = math.sqrt(diff_sq)
    rel = (diff_l2 / ref_l2) if ref_l2 > 0 else (0.0 if diff_l2 == 0 else float("inf"))
    return {"nan_count": nan_count, "inf_count": inf_count,
            "relative_l2": rel, "max_abs_diff": max_abs_diff}


def load_dump_records(path: str) -> list:
    p = Path(path)
    files = []
    if p.is_dir():
        files = sorted([q for q in p.rglob("*") if q.is_file()])
    elif p.is_file():
        files = [p]
    out = []
    for f in files:
        try:
            text = f.read_text(errors="replace")
        except Exception:
            continue
        parsed_any = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "{" not in line:
                continue
            brace = line.find("{")
            obj = _decode_obj_at(line, brace)
            if isinstance(obj, dict) and any(k in obj for k in (
                    "layer", "nan_count", "relative_L2", "relative_l2", "values", "max_abs_diff")):
                out.append(obj)
                parsed_any = True
        if not parsed_any:
            try:
                whole = json.loads(text)
                if isinstance(whole, dict):
                    out.append(whole)
                elif isinstance(whole, list):
                    out.extend([x for x in whole if isinstance(x, dict)])
            except Exception:
                pass
    return out


def evaluate_dump_record(obj: dict, default_residency: str, ref_obj: dict | None = None) -> dict:
    residency = str(obj.get("residency", default_residency)).lower()
    if residency not in ("resident", "spilled"):
        residency = default_residency
    max_abs_limit = DUMP_MAX_ABS_LIMIT_RESIDENT if residency == "resident" else DUMP_MAX_ABS_LIMIT_SPILLED
    values = _as_values(obj)
    ref_values = _as_values(ref_obj) if isinstance(ref_obj, dict) else None
    failures = []
    layer = obj.get("layer")
    nan_count = obj.get("nan_count")
    inf_count = obj.get("inf_count")
    rel = obj.get("relative_L2", obj.get("relative_l2"))
    mad = obj.get("max_abs_diff")
    max_abs_basis = "max_abs_diff" if mad is not None else None
    if ref_obj is not None and ref_values is not None and values is not None:
        dm = _diff_metrics(values, ref_values)
        if dm.get("error"):
            failures.append(dm["error"])
        else:
            nan_count = int(dm["nan_count"])
            inf_count = int(dm["inf_count"])
            rel = dm["relative_l2"]
            mad = dm["max_abs_diff"]
            max_abs_basis = "computed_values_diff"
    elif values is not None and isinstance(obj.get("reference"), list):
        try:
            dm = _diff_metrics(values, [float(x) for x in obj["reference"]])
            if dm.get("error"):
                failures.append(dm["error"])
            else:
                nan_count = int(dm["nan_count"])
                inf_count = int(dm["inf_count"])
                rel = dm["relative_l2"]
                mad = dm["max_abs_diff"]
                max_abs_basis = "computed_values_diff"
        except (TypeError, ValueError):
            failures.append("invalid embedded reference tensor values")
    if values is not None:
        vstats = _tensor_stats(values)
        nan_count = max(int(nan_count or 0), vstats["nan_count"])
        inf_count = max(int(inf_count or 0), vstats["inf_count"])
    nan_count = int(nan_count or 0)
    inf_count = int(inf_count or 0)
    if mad is None and "max_abs" in obj and "l2" not in obj:
        mad = obj.get("max_abs")
        max_abs_basis = "max_abs"
    if ref_obj is not None and rel is None and mad is None:
        failures.append(f"layer {layer}: reference provided but no tensor values/diff metrics")
    if nan_count != 0 or inf_count != 0:
        failures.append(f"layer {layer}: non-finite dump nan={nan_count} inf={inf_count}")
    rel_ok = None
    if rel is not None:
        try:
            rel_f = float(rel)
            rel_ok = math.isfinite(rel_f) and rel_f <= DUMP_REL_L2_LIMIT
            if not rel_ok:
                failures.append(f"layer {layer}: relative_L2 {rel_f} > {DUMP_REL_L2_LIMIT}")
        except (TypeError, ValueError):
            rel_ok = False
            failures.append(f"layer {layer}: invalid relative_L2 {rel!r}")
    mad_ok = None
    if mad is not None:
        try:
            mad_f = float(mad)
            mad_ok = math.isfinite(mad_f) and mad_f <= max_abs_limit
            if not mad_ok:
                failures.append(f"layer {layer}: max_abs {mad_f} > {max_abs_limit} ({residency})")
        except (TypeError, ValueError):
            mad_ok = False
            failures.append(f"layer {layer}: invalid max_abs {mad!r}")
    if rel is None and mad is None and not failures:
        failures.append(f"layer {layer}: no relative_L2/max_abs parity metrics")
    if obj.get("ok") is False:
        failures.append(f"layer {layer}: dump ok=false ({obj.get('error', '')})")
    elif obj.get("error"):
        failures.append(f"layer {layer}: dump error={obj.get('error')}")
    return {
        "layer": layer,
        "residency": residency,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "nan_inf_ok": nan_count == 0 and inf_count == 0,
        "relative_L2": float(rel) if isinstance(rel, (int, float)) else None,
        "relative_L2_ok": rel_ok,
        "max_abs": float(mad) if isinstance(mad, (int, float)) else None,
        "max_abs_basis": max_abs_basis,
        "max_abs_ok": mad_ok,
        "max_abs_limit": max_abs_limit,
        "hard_max_abs_limit": DUMP_MAX_ABS_LIMIT_SPILLED,
        "resident_max_abs_limit": DUMP_MAX_ABS_LIMIT_RESIDENT,
        "relative_L2_limit": DUMP_REL_L2_LIMIT,
        "pass": len(failures) == 0,
        "failures": failures,
    }


def collect_layer_dumps(args, obs_dir: str, backend_dump_objs: list | None = None) -> dict:
    ref_path = getattr(args, "dump_layer_ref", "") or ""
    default_residency = "resident" if getattr(args, "mode", "full") == "full" else "spilled"
    candidate_objs = [o for o in (backend_dump_objs or []) if isinstance(o, dict)]
    ref_objs = load_dump_records(ref_path) if ref_path else []
    ref_seen = set()
    if ref_path:
        p = Path(ref_path)
        if p.is_dir():
            ref_seen = {str(q.resolve()) for q in p.rglob("*") if q.is_file()}
        elif p.is_file():
            ref_seen = {str(p.resolve())}
    if getattr(args, "dump_layer", ""):
        candidate_objs.extend(load_dump_records(args.dump_layer))
    else:
        scan_files = []
        for root, _, files in os.walk(obs_dir):
            for fn in files:
                if "dump" in fn.lower() or "layer_tap" in fn.lower() or fn.endswith(".tap"):
                    fp = Path(root) / fn
                    if str(fp.resolve()) not in ref_seen:
                        scan_files.append(str(fp))
        for fp in scan_files:
            candidate_objs.extend(load_dump_records(fp))
    ref_map = {}
    for idx, robj in enumerate(ref_objs):
        layer = robj.get("layer", idx)
        ref_map[layer] = robj
    records = []
    failures = []
    for idx, obj in enumerate(candidate_objs):
        layer = obj.get("layer", idx)
        ref_obj = ref_map.get(layer) if ref_map else None
        if ref_map and ref_obj is None:
            ref_obj = None
            failures.append(f"layer {layer}: no matching reference dump")
        records.append(evaluate_dump_record(obj, default_residency, ref_obj))
    if getattr(args, "dump_layer", "") and not records:
        failures.append("--dump-layer specified but no layer dump found")
    if ref_map and len(ref_map) != len(candidate_objs):
        failures.append(f"reference/candidate dump count mismatch {len(ref_map)} != {len(candidate_objs)}")
    for rec in records:
        failures.extend(rec["failures"])
    rel_vals = [r["relative_L2"] for r in records if isinstance(r["relative_L2"], (int, float))]
    mad_vals = [r["max_abs"] for r in records if isinstance(r["max_abs"], (int, float))]
    return {
        "checked": len(records),
        "pass": len(failures) == 0 and (not getattr(args, "dump_layer", "") or len(records) > 0),
        "nan_inf_zero": all(r["nan_inf_ok"] for r in records) if records else True,
        "relative_L2_ok": all(r["relative_L2_ok"] is not False for r in records) if records else True,
        "max_abs_ok": all(r["max_abs_ok"] is not False for r in records) if records else True,
        "relative_L2_limit": DUMP_REL_L2_LIMIT,
        "max_abs_limit_spilled": DUMP_MAX_ABS_LIMIT_SPILLED,
        "max_abs_limit_resident": DUMP_MAX_ABS_LIMIT_RESIDENT,
        "max_relative_L2_observed": max(rel_vals) if rel_vals else None,
        "max_abs_observed": max(mad_vals) if mad_vals else None,
        "records": records,
        "failures": failures,
    }


# ---------------- launch resolution / engine plan ----------------
def _replace_flag(argv: list, flag: str, value: str) -> list:
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag and i + 1 < len(out):
            out[i + 1] = value
            return out
    out.extend([flag, value])
    return out


def engine_plan_launch(args, oracle: dict, obs_dir: str, cap_mib: int | None = None) -> dict | None:
    if not args.t4x2_engine:
        return None
    eng = Path(args.t4x2_engine)
    if not eng.exists():
        fail(f"--t4x2-engine path does not exist: {eng}")
    plan_obs = Path(obs_dir) / "plan_probe"
    plan_obs.mkdir(parents=True, exist_ok=True)
    cmd = [str(eng), "--plan-only", "--model", str(oracle["data"].get("architecture", args.model)),
           "--obs-dir", str(plan_obs), "--ring-mib", str(args.ring_mib),
           "--t4x2-tp-cache", str(int(getattr(args, "t4x2_tp_cache", 1) or 0)),
           "--p2p", args.p2p, "--profile", "step",
           "--parity-oracle", str(oracle["path"])]
    if args.model_path:
        cmd += ["--model-path", args.model_path]
    eff_cap = args.cap_vram_mib if cap_mib is None else cap_mib
    if eff_cap:
        cmd += ["--cap-vram-mib", str(eff_cap)]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    if cp.returncode != 0:
        fail(f"t4x2-engine --plan-only failed ({cp.returncode}): {cp.stderr.strip()}")
    jsonl = plan_obs / "obs.jsonl"
    mem = None
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("event") == "memory_plan":
                mem = obj
    if not mem:
        fail("t4x2-engine --plan-only produced no memory_plan event")
    env = {}
    for kv in mem.get("env", []):
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
    spilled = float(mem.get("spilled_routed_gib",
                            float(mem.get("capacity", {}).get("spilled_routed_gib", 0.0)) or 0.0) or 0.0)
    has_spill = bool(mem.get("has_spill", spilled > 1e-9))
    return {
        "launch_args": list(mem.get("launch_args", [])),
        "env": env,
        "split_mode": mem.get("split_mode", "layer"),
        "moe_cache_mib": int(mem.get("moe_cache_mib", 0)),
        "p2p": bool(mem.get("p2p_matrix", False)),
        "has_spill": has_spill,
        "spilled_routed_gib": spilled,
        "pin_cap_mib": int(mem.get("pin_cap_mib", 0) or 0),
        "t4x2_tp_cache": int(mem.get("t4x2_tp_cache", 0) or 0),
        "vram_guard_mib": int(mem.get("vram_guard_mib", 0) or 0),
        "capacity": mem.get("capacity", {}),
        "source": "t4x2-engine",
    }


def resolve_launch(args, oracle: dict, obs_dir: str, cap_mib: int | None = None) -> dict:
    # Single source of truth: t4x2-engine --plan-only. No fallback launch, no
    # sm75 flag injection, no moe/split overrides.
    if not getattr(args, "t4x2_engine", ""):
        fail("resolve_launch requires --t4x2-engine (plan-only is the single source of truth; "
             "fallback launch deleted)")
    plan = engine_plan_launch(args, oracle, obs_dir, cap_mib=cap_mib)
    if plan is None:
        fail("t4x2-engine --plan-only returned no plan")
    model_ref = args.model_path or str(oracle["data"].get("model_filename", "model.gguf"))
    if len(plan["launch_args"]) < 2 or plan["launch_args"][0] != "-m":
        plan["launch_args"] = ["-m", model_ref] + plan["launch_args"]
    else:
        plan["launch_args"][1] = model_ref
    if int(getattr(args, "t4x2_tp_cache", 1) or 0) == 1:
        la = plan["launch_args"]
        env = plan.get("env", {})
        has_tensor = any(la[i] in ("-sm", "--split-mode") and i + 1 < len(la) and la[i + 1] == "tensor"
                         for i in range(len(la)))
        if not has_tensor or plan.get("split_mode") != "tensor":
            fail(f"--t4x2-tp-cache 1 requires -sm tensor (never -sm layer), got split_mode="
                 f"{plan.get('split_mode')!r} launch_args={la!r}")
        for key, want in (("T4X2_TP_CACHE", "1"), ("T4X2_RING_MIB", "256"), ("T4X2_OBS_MOE", "1")):
            if str(env.get(key, "")) != want:
                fail(f"--t4x2-tp-cache 1 requires plan env {key}={want}, got {env.get(key)!r}")
        if not str(env.get("T4X2_TP_CACHE_GUARD_MIB", "")).isdigit():
            fail("--t4x2-tp-cache 1 requires plan env T4X2_TP_CACHE_GUARD_MIB=<9600|13887>, "
                 f"got {env.get('T4X2_TP_CACHE_GUARD_MIB')!r}")
        if "GGML_CUDA_DISABLE_GRAPHS" in env:
            fail("--t4x2-tp-cache 1 requires GGML_CUDA_DISABLE_GRAPHS unset in plan env")
    return plan


def _launch_has_spill(launch: dict) -> bool:
    hs = launch.get("has_spill")
    if hs is not None:
        return bool(hs)
    return bool(float(launch.get("capacity", {}).get("spilled_routed_gib", 0.0) or 0.0) > 1e-9)


# ---------------- bench case planning / parity / bench ----------------
def build_bench_cases(args, baseline: dict) -> list:
    cases = []
    base = "The quick brown fox jumps over the lazy dog. "
    for m in args.pp_lengths:
        repeats = max(1, int(math.ceil(m / 9.0)))
        cases.append({"id": f"pp_m{m}", "kind": "pp", "prompt": base * repeats,
                      "n_predict": 1, "target_m": m})
    for p in baseline.get("prompts", []):
        cases.append({"id": f"pp_{p.get('id', 'prompt')}", "kind": "pp",
                      "prompt": p.get("prompt_text", ""),
                      "n_predict": 1, "target_m": p.get("prompt_token_count", 0)})
    p0 = (baseline.get("prompts") or [{}])[0]
    tg_prompt = p0.get("prompt_text", "The capital of France is")
    for n in args.tg_tokens:
        cases.append({"id": f"tg_n{n}", "kind": "tg", "prompt": tg_prompt,
                      "n_predict": n, "target_m": 0})
    return cases


def interleaved_order(repeats: int) -> list:
    order = []
    for _ in range(repeats):
        order.extend(["A", "B", "A"])
    return order


def candidate_cap_mib(args) -> int:
    if args.cap_vram_mib:
        return args.cap_vram_mib
    return 20000 if args.mode == "cap" else 0


def run_parity(args, daemon: BackendDaemon, baseline: dict) -> dict:
    limit = FULL_MAX_ABS_LOGP if args.mode == "full" else CAP_MAX_ABS_LOGP
    prompts_out = []
    failures = []
    prompts = baseline.get("prompts", [])
    if not prompts:
        failures.append("oracle baseline has no prompts")
    for idx, p in enumerate(prompts):
        expected_ids = [int(x) for x in p.get("generated_token_ids", [])]
        expected_lp = [float(x) for x in p.get("chosen_logprobs", [])]
        pid = str(p.get("id", f"p{idx}"))
        n_predict = len(expected_ids) if expected_ids else 64
        resp = None
        err = None
        try:
            resp = daemon.complete(str(p.get("prompt_text", "")), n_predict)
        except CompletionError as exc:
            err = str(exc)
        run_failures = []
        actual_ids = []
        actual_lp = []
        actual_margins = []
        matched = 0
        exact = False
        max_abs = None
        lp_ok = False
        timings = {}
        if resp is None:
            run_failures.append(f"completion error: {err}")
        else:
            timings = resp.get("timings", {})
            actual_ids = [int(x) for x in resp.get("tokens", [])]
            actual_lp = [float(x) for x in resp.get("chosen_logprobs", [])]
            _m = resp.get("margins") or []
            actual_margins = [float(x) if isinstance(x, (int, float)) else None for x in _m]
            matched = sum(1 for a, b in zip(actual_ids, expected_ids) if a == b)
            exact = len(actual_ids) == len(expected_ids) and actual_ids == expected_ids
            if not exact:
                if len(actual_ids) != len(expected_ids):
                    run_failures.append(
                        f"token id length mismatch got {len(actual_ids)} expected {len(expected_ids)}")
                else:
                    first_bad = next((i for i, (a, b) in enumerate(zip(actual_ids, expected_ids))
                                      if a != b), None)
                    run_failures.append(
                        f"token ids mismatch {matched}/{len(expected_ids)} first_diff={first_bad}")
            if expected_lp:
                if len(actual_lp) != len(expected_lp):
                    lp_ok = False
                    run_failures.append(
                        f"chosen_logprobs count {len(actual_lp)} != {len(expected_lp)}")
                else:
                    max_abs = max(abs(a - b) for a, b in zip(actual_lp, expected_lp))
                    lp_ok = math.isfinite(max_abs) and max_abs <= limit
                    if not lp_ok:
                        run_failures.append(
                            f"chosen logprob max_abs {max_abs:.6f} > {limit}")
            else:
                lp_ok = False
                run_failures.append("no expected chosen_logprobs in oracle baseline (fail-closed)")
        ok = len(run_failures) == 0
        if not ok:
            failures.extend([f"parity {pid}: {f}" for f in run_failures])
        prompts_out.append({
            "id": pid,
            "expected_token_ids": list(expected_ids),
            "actual_token_ids": list(actual_ids),
            "margins": list(actual_margins),
            "expected_margins": p.get("margins") if isinstance(p.get("margins"), list) else None,
            "expected_token_count": len(expected_ids),
            "actual_token_count": len(actual_ids),
            "matched_tokens": matched,
            "exact_token_match": bool(exact),
            "expected_logprobs": len(expected_lp),
            "matched_logprobs": len(actual_lp),
            "max_abs_chosen_logprob_diff": max_abs,
            "max_abs_limit": limit,
            "logprob_ok": bool(lp_ok),
            "timings": timings,
            "ok": ok,
            "failures": run_failures,
        })
    return {"mode": args.mode, "max_abs_limit": limit, "prompts": prompts_out,
            "pass": len(failures) == 0, "failures": failures}


def run_bench(args, daemons: dict, baseline: dict, obs_dir: str) -> dict:
    cases = build_bench_cases(args, baseline)
    order = interleaved_order(args.repeats)
    case_results = {}
    failures = []
    for case in cases:
        per_label = {"A": [], "B": []}
        run_records = []
        for rep_idx, label in enumerate(order):
            daemon = daemons[label]
            resp = None
            err = None
            try:
                resp = daemon.complete(case["prompt"], case["n_predict"])
            except CompletionError as exc:
                err = str(exc)
            timings = {}
            metric = None
            ok = False
            if resp is not None:
                timings = resp.get("timings", {})
                key = "prompt_per_second" if case["kind"] == "pp" else "predicted_per_second"
                val = timings.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    metric = float(val)
                    ok = True
                else:
                    err = f"missing finite timings.{key}"
            if not ok:
                failures.append(
                    f"bench {case['id']} run {rep_idx}/{label}: {err or 'missing metric'}")
            else:
                per_label[label].append(float(metric))
            run_records.append({
                "index": rep_idx,
                "label": label,
                "cap_vram_mib": 0 if label == "A" else candidate_cap_mib(args),
                "tok_s": metric,
                "timings": timings,
                "generated_token_count": len(resp.get("tokens", [])) if resp else 0,
                "ok": ok,
                "error": err,
            })
        summary = {}
        for label in ("A", "B"):
            vals = per_label[label]
            if vals:
                summary[label] = {
                    "median_tok_s": statistics.median(vals),
                    "min_tok_s": min(vals),
                    "max_tok_s": max(vals),
                    "n": len(vals),
                }
        if summary.get("A") and summary.get("B") and summary["A"]["median_tok_s"] > 0:
            summary["B_over_A"] = summary["B"]["median_tok_s"] / summary["A"]["median_tok_s"]
        case_results[case["id"]] = {
            "kind": case["kind"],
            "n_predict": case["n_predict"],
            "target_m": case["target_m"],
            "runs": run_records,
            "summary": summary,
        }
    pp_summary = {cid: rec["summary"] for cid, rec in case_results.items() if rec["kind"] == "pp"}
    tg_summary = {cid: rec["summary"] for cid, rec in case_results.items() if rec["kind"] == "tg"}
    return {"order": order, "repeats": args.repeats, "cases": case_results,
            "pp": pp_summary, "tg": tg_summary,
            "pass": len(failures) == 0, "failures": failures}


def _select_phase_case(args, cases: dict, kind: str) -> str | None:
    ids = [cid for cid, rec in cases.items() if rec.get("kind") == kind]
    if not ids:
        return None
    if kind == "pp":
        wanted = f"pp_m{max(getattr(args, 'pp_lengths', []) or [0])}"
    else:
        wanted = f"tg_n{max(getattr(args, 'tg_tokens', []) or [0])}"
    if wanted in cases and cases.get(wanted, {}).get("summary", {}).get("B"):
        return wanted
    for cid in ids:
        if cases[cid].get("summary", {}).get("B"):
            return cid
    return None


def bench_phase_metrics(args, bench: dict) -> tuple[dict, dict]:
    phase_tok_s = {"pp": None, "tg": None}
    phase_elapsed_s = {"pp": None, "tg": None}
    cases = bench.get("cases", {}) if isinstance(bench, dict) else {}
    for kind, phase in (("pp", "pp"), ("tg", "tg")):
        cid = _select_phase_case(args, cases, kind)
        if cid is None:
            continue
        run_toks = []
        run_elapsed = []
        for run in cases[cid].get("runs", []):
            if run.get("label") != "B" or not run.get("ok"):
                continue
            if isinstance(run.get("tok_s"), (int, float)):
                run_toks.append(float(run["tok_s"]))
            timings = run.get("timings") or {}
            key = "prompt_ms" if kind == "pp" else "predicted_ms"
            val = timings.get(key)
            if isinstance(val, (int, float)) and val > 0:
                run_elapsed.append(float(val) / 1000.0)
        if run_toks:
            phase_tok_s[phase] = statistics.median(run_toks)
        if run_elapsed:
            phase_elapsed_s[phase] = statistics.median(run_elapsed)
    return phase_tok_s, phase_elapsed_s


# ---------------- teardown gates / receipt / main ----------------
def cgroup_oom_ok(cgroup: dict, allow_no_gpu: bool) -> bool:
    if cgroup.get("available"):
        return cgroup.get("oom_kill") == 0
    return bool(allow_no_gpu)


def gpu_teardown_check(gpu: GpuMonitor, post: dict, allow_no_gpu: bool) -> dict:
    if not gpu.available or not post:
        return {
            "available": gpu.available,
            "peak_mib": {str(k): v for k, v in gpu.peak_mib.items()},
            "samples": gpu.samples,
            "post_teardown_mib": {},
            "hard_bar_mib": LOCAL_BAR_MIB,
            "within_hard_bar": False,
            "at_target_0_0": False,
            "pass": bool(allow_no_gpu and not gpu.available),
            "error": "nvidia-smi unavailable" if not gpu.available else "no GPU telemetry",
        }
    post_mib = {str(idx): float(row["used_mib"]) for idx, row in post.items()}
    peak = {str(idx): max(float(gpu.peak_mib.get(idx, 0.0)), float(post[idx]["used_mib"]))
            for idx in post}
    within = all(v <= LOCAL_BAR_MIB for v in post_mib.values()) if post_mib else False
    at_target = all(v == 0.0 for v in post_mib.values()) if post_mib else False
    return {
        "available": True,
        "peak_mib": peak,
        "samples": gpu.samples,
        "post_teardown_mib": post_mib,
        "hard_bar_mib": LOCAL_BAR_MIB,
        "within_hard_bar": within,
        "at_target_0_0": at_target,
        "pass": within,
    }


def load_hardware_config(path=None) -> dict:
    p = Path(path) if path else DEFAULT_HW_CONFIG
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"cannot read hardware config {p}: {exc}")
    if not isinstance(cfg, dict):
        fail(f"hardware config {p} is not a JSON object")
    cfg = dict(cfg)
    if "safety_ceiling_mib" not in cfg:
        per = cfg.get("vram_per_gpu_mib")
        head = cfg.get("vram_safety_headroom_mib")
        if isinstance(per, (int, float)) and isinstance(head, (int, float)):
            cfg["safety_ceiling_mib"] = float(per) - float(head)
    return cfg


def _deep_get(receipt: dict, path: tuple):
    cur = receipt
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _pick(receipt: dict, *paths):
    for path in paths:
        v = _deep_get(receipt, path)
        if v is not None:
            return v
    return None


def _fnum(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)) and math.isfinite(float(x)):
        return float(x)
    return None


def throughput_bars(phase_profile: str, p2p_matrix, ar_count, mode: str) -> dict:
    if phase_profile not in PHASE_PROFILES:
        raise ValueError(f"phase_profile must be one of {PHASE_PROFILES}, got {phase_profile!r}")
    if mode not in ("full", "cap"):
        raise ValueError(f"mode must be 'full' or 'cap', got {mode!r}")
    phase3 = phase_profile == "phase3"
    if p2p_matrix:
        return {
            "decode_tok_s": 80.0 if mode == "full" else 60.0,
            "pp256_tok_s": 350.0 if phase3 else None,
            "pp1024_tok_s": 750.0 if phase3 else 650.0,
        }
    if mode == "full":
        if ar_count is None:
            raise ValueError("Regime C full decode bar requires ar_count")
        decode = float(math.floor(80 * 12.5 / (12.5 + float(ar_count) * 0.02618)))
    else:
        decode = 55.0
    return {
        "decode_tok_s": decode,
        "pp256_tok_s": 340.0 if phase3 else None,
        "pp1024_tok_s": 700.0 if phase3 else 650.0,
    }


def _gpu_list(v):
    if isinstance(v, list):
        out = [_fnum(x) for x in v]
        return out if out and all(x is not None for x in out) else None
    if isinstance(v, dict):
        try:
            keys = sorted(v.keys(), key=lambda k: int(k))
        except Exception:
            return None
        out = [_fnum(v[k]) for k in keys]
        return out if out and all(x is not None for x in out) else None
    return None


def evaluate_receipt_ok(receipt: dict, hw_cfg: dict, phase_profile: str) -> bool:
    """Exact fail-closed 9-clause receipt["ok"] predicate. Mutates receipt with
    ok / clause_results / failure_reasons. Parity fail voids ALL perf PASS (clause 1)."""
    if phase_profile not in PHASE_PROFILES:
        raise ValueError(f"phase_profile must be one of {PHASE_PROFILES}, got {phase_profile!r}")
    hw = hw_cfg if isinstance(hw_cfg, dict) else {}
    mode = receipt.get("mode") or _deep_get(receipt, ("parity", "mode")) or "full"
    results = {}
    reasons = []

    def clause(name, ok, reason):
        results[name] = bool(ok)
        if not ok:
            reasons.append(reason)
        return bool(ok)

    # Clause 1: governing parity (CPU FP32-accum governs; >=256 greedy tokens x 3 prompts)
    c1_ok, c1_reason = True, ""
    parity = receipt.get("parity") if isinstance(receipt.get("parity"), dict) else {}
    prompts = parity.get("prompts") if isinstance(parity.get("prompts"), list) else []
    limit_lp = FULL_MAX_ABS_LOGP if mode == "full" else CAP_MAX_ABS_LOGP
    dump = receipt.get("dump_layer") if isinstance(receipt.get("dump_layer"), dict) else {}
    records = dump.get("records") if isinstance(dump.get("records"), list) else []
    dump_checked = dump.get("checked", len(records))
    dump_ok = isinstance(dump_checked, (int, float)) and dump_checked > 0 and len(records) > 0
    if dump_ok:
        for rec in records:
            if not isinstance(rec, dict):
                dump_ok = False
                break
            rel = _fnum(rec.get("relative_L2", rec.get("relative_l2", rec.get("rel_L2"))))
            mad = _fnum(rec.get("max_abs", rec.get("max_abs_diff", rec.get("max_abs_lp"))))
            if rel is None or mad is None or rel > 1e-2 or mad > limit_lp:
                dump_ok = False
                break
    if len(prompts) < 3:
        c1_ok, c1_reason = False, f"clause1 governing parity: need >=3 prompts, got {len(prompts)}"
    else:
        for p in prompts:
            if not isinstance(p, dict):
                c1_ok, c1_reason = False, "clause1 governing parity: malformed prompt record"
                break
            pid = p.get("id", "?")
            exp_ids = p.get("expected_token_ids") or p.get("expected_ids")
            act_ids = p.get("actual_token_ids") or p.get("actual_ids") or p.get("generated_token_ids")
            if not isinstance(exp_ids, list) or not isinstance(act_ids, list):
                c1_ok, c1_reason = False, f"clause1 governing parity: prompt {pid} missing token id lists"
                break
            if len(exp_ids) < 256:
                c1_ok, c1_reason = False, (
                    f"clause1 governing parity: prompt {pid} only {len(exp_ids)} expected tokens (<256)")
                break
            if len(act_ids) != len(exp_ids):
                c1_ok, c1_reason = False, (
                    f"clause1 governing parity: prompt {pid} token count {len(act_ids)} != {len(exp_ids)}")
                break
            mx = _fnum(p.get("max_abs_chosen_logprob_diff"))
            if (mx is not None and mx > limit_lp) or (p.get("logprob_ok") is False):
                c1_ok, c1_reason = False, (
                    f"clause1 governing parity: prompt {pid} chosen-logprob max_abs {mx} > {limit_lp}")
                break
            margins = p.get("margins") or p.get("actual_margins")
            exp_margins = p.get("expected_margins")
            bad = None
            for i, (a, e) in enumerate(zip(act_ids, exp_ids)):
                if a == e:
                    continue
                m = None
                if isinstance(exp_margins, list) and i < len(exp_margins):
                    m = _fnum(exp_margins[i])
                if m is None and isinstance(margins, list) and i < len(margins):
                    m = _fnum(margins[i])
                if m is None or m >= 0.05:
                    bad = (f"clause1 governing parity: prompt {pid} token {i} mismatch "
                           f"(actual={a} expected={e}) with margin={m} >= 0.05 or missing")
                    break
                if not dump_ok:
                    bad = (f"clause1 governing parity: prompt {pid} token {i} tie mismatch "
                           f"(margin={m} < 0.05) without dump-layer proof "
                           f"(per-layer rel_L2 <= 1e-2 and max_abs_lp <= {limit_lp})")
                    break
            if bad:
                c1_ok, c1_reason = False, bad
                break
    clause("clause1_parity", c1_ok, c1_reason or "clause1 governing parity FAILED")

    # Clause 2: zero post-boot GGUF / GCSFuse I/O
    fd_closed = _pick(receipt, ("gguf_fd_closed",), ("moe_telemetry", "gguf_fd_closed"),
                      ("telemetry", "gguf_fd_closed"), ("gguf", "fd_closed"))
    post_bytes = _pick(receipt, ("gguf_post_boot_read_bytes",),
                       ("moe_telemetry", "gguf_post_boot_read_bytes"),
                       ("telemetry", "gguf_post_boot_read_bytes"), ("gguf", "post_boot_read_bytes"))
    rchar = _pick(receipt, ("rchar_delta",), ("gguf", "rchar_delta"),
                  ("telemetry", "rchar_delta"))
    c2_ok = fd_closed is True and _fnum(post_bytes) == 0.0 and _fnum(rchar) == 0.0
    clause("clause2_zero_post_boot_io", c2_ok,
           f"clause2 zero post-boot GGUF IO: gguf_fd_closed={fd_closed!r} "
           f"gguf_post_boot_read_bytes={post_bytes!r} rchar_delta={rchar!r} (need True/0/0)")

    # Clause 3: cgroup safety
    cg = receipt.get("cgroup") if isinstance(receipt.get("cgroup"), dict) else {}
    oom = _pick(receipt, ("oom_kill",), ("cgroup", "oom_kill"))
    anon_mib = _fnum(cg.get("anon_mib"))
    file_mib = _fnum(cg.get("file_mib"))
    peak_mib_cg = _fnum(cg.get("memory_peak_mib"))
    if anon_mib is None and isinstance(cg.get("anon"), (int, float)):
        anon_mib = float(cg["anon"]) / 1048576.0
    if file_mib is None and isinstance(cg.get("file"), (int, float)):
        file_mib = float(cg["file"]) / 1048576.0
    if peak_mib_cg is None and isinstance(cg.get("memory_peak"), (int, float)):
        peak_mib_cg = float(cg["memory_peak"]) / 1048576.0
    ceiling = _fnum(hw.get("host_ram_ceiling_mib"))
    headroom = _fnum(hw.get("host_ram_headroom_mib"))
    cg_ok = (oom == 0 and ceiling is not None and headroom is not None
             and anon_mib is not None and file_mib is not None and peak_mib_cg is not None
             and (anon_mib + file_mib) <= ceiling - headroom
             and peak_mib_cg <= ceiling - headroom)
    clause("clause3_cgroup_safety", cg_ok,
           f"clause3 cgroup safety: oom_kill={oom!r} anon+file_mib="
           f"{(anon_mib + file_mib) if anon_mib is not None and file_mib is not None else None!r} "
           f"memory_peak_mib={peak_mib_cg!r} ceiling={ceiling!r} headroom={headroom!r}")

    # Clause 4: VRAM & ledger closure
    peaks = _gpu_list(_pick(receipt, ("vram_peak_mib",), ("gpu_peak_mib",),
                            ("vram", "peak_mib"), ("vram", "cuda_peak_mib"),
                            ("nvidia_smi", "peak_mib")))
    ledger = _gpu_list(_pick(receipt, ("ledger_mib",), ("vram", "ledger_mib")))
    if mode == "cap":
        vram_limit = _fnum(hw.get("engine_cap20_guard_mib"))
        limit_name = "engine_cap20_guard_mib"
    else:
        vram_limit = _fnum(hw.get("safety_ceiling_mib"))
        if vram_limit is None:
            per = _fnum(hw.get("vram_per_gpu_mib")); hd = _fnum(hw.get("vram_safety_headroom_mib"))
            vram_limit = (per - hd) if per is not None and hd is not None else None
        limit_name = "safety_ceiling_mib"
    c4_ok = True
    c4_reason = ""
    if peaks is None or vram_limit is None:
        c4_ok, c4_reason = False, f"clause4 VRAM: peaks={peaks!r} {limit_name}={vram_limit!r} (missing)"
    elif any(pk > vram_limit for pk in peaks):
        c4_ok, c4_reason = False, f"clause4 VRAM: peak_mib={peaks!r} exceeds {limit_name}={vram_limit!r}"
    elif ledger is None or len(ledger) != len(peaks):
        c4_ok, c4_reason = False, f"clause4 ledger closure: ledger_mib={ledger!r} peaks={peaks!r} (missing/mismatch)"
    elif any(abs(pk - lg) > 256.0 for pk, lg in zip(peaks, ledger)):
        c4_ok, c4_reason = False, f"clause4 ledger closure: abs(cuda_peak - ledger) > 256 MiB/GPU peaks={peaks!r} ledger={ledger!r}"
    clause("clause4_vram_ledger", c4_ok, c4_reason or "clause4 VRAM & ledger closure FAILED")

    # Clause 5: pinned memory ceiling
    pinned = _fnum(_pick(receipt, ("pinned_mib",), ("moe_telemetry", "pinned_mib"),
                         ("telemetry", "pinned_mib")))
    hard_cap = _fnum(hw.get("pinned_hard_cap_mib"))
    c5_ok = pinned is not None and pinned <= 512.0 and hard_cap is not None and pinned <= hard_cap
    clause("clause5_pinned_ceiling", c5_ok,
           f"clause5 pinned ceiling: pinned_mib={pinned!r} (need <=512 and <= pinned_hard_cap_mib={hard_cap!r})")

    # Clause 6: teardown
    teardown = _pick(receipt, ("teardown_vram_mib",), ("vram", "teardown_mib"))
    if teardown is None:
        teardown = _gpu_list(_deep_get(receipt, ("nvidia_smi", "post_teardown_mib")))
        # post_teardown as dict is handled by _gpu_list only for dict; list already handled above
        if isinstance(_deep_get(receipt, ("nvidia_smi", "post_teardown_mib")), dict):
            teardown = _gpu_list(_deep_get(receipt, ("nvidia_smi", "post_teardown_mib")))
    c6_ok = (isinstance(teardown, list) and len(teardown) == 2
             and all(_fnum(x) == 0.0 for x in teardown))
    clause("clause6_teardown", c6_ok,
           f"clause6 teardown: teardown_vram_mib={teardown!r} (need [0, 0])")

    # Clause 7: graph & sync discipline
    meta_syncs = _pick(receipt, ("meta_split1_syncs",), ("graph_sync", "meta_split1_syncs"),
                       ("moe_telemetry", "meta_split1_syncs"))
    hc_pct = _fnum(_pick(receipt, ("host_call_overhead_pct",), ("graph_sync", "host_call_overhead_pct"),
                         ("moe_telemetry", "host_call_overhead_pct")))
    hc_us = _fnum(_pick(receipt, ("host_call_us_per_layer",), ("graph_sync", "host_call_us_per_layer"),
                        ("moe_telemetry", "host_call_us_per_layer")))
    c7_ok = (_fnum(meta_syncs) == 0.0 and hc_pct is not None and hc_pct <= 2.0
             and hc_us is not None and hc_us <= 6.0)
    clause("clause7_graph_sync", c7_ok,
           f"clause7 graph & sync: meta_split1_syncs={meta_syncs!r} (need 0) "
           f"host_call_overhead_pct={hc_pct!r} (need <=2.0) host_call_us_per_layer={hc_us!r} (need <=6.0)")

    # Clause 8: all 4 real counters present & non-theatre
    moe = receipt.get("moe_telemetry") if isinstance(receipt.get("moe_telemetry"), dict) else {}
    sync_c = _pick(receipt, ("sync_counter",), ("moe_telemetry", "sync_counter"))
    recapture_c = _pick(receipt, ("graph_recapture_count",), ("moe_telemetry", "graph_recapture_count"))
    spilled_c = _pick(receipt, ("spilled_expert_cpu_fallback_count",),
                      ("moe_telemetry", "spilled_expert_cpu_fallback_count"))
    hot_c = _pick(receipt, ("hot_eviction_on_miss_count",), ("moe_telemetry", "hot_eviction_on_miss_count"))
    exposed = _pick(receipt, ("exposed_h2d_ms",), ("moe_telemetry", "exposed_h2d_ms"))
    wired = _pick(receipt, ("counters_wired",), ("moe_telemetry", "counters_wired"))
    exposed_present = moe.get("exposed_h2d_ms_present")
    c8_ok = (wired is True and _fnum(sync_c) is not None and _fnum(recapture_c) is not None
             and _fnum(spilled_c) == 0.0 and _fnum(hot_c) == 0.0
             and _fnum(exposed) is not None and exposed_present is not False)
    clause("clause8_counters", c8_ok,
           f"clause8 counters: counters_wired={wired!r} sync_counter={sync_c!r} "
           f"graph_recapture_count={recapture_c!r} spilled_expert_cpu_fallback_count={spilled_c!r} "
           f"hot_eviction_on_miss_count={hot_c!r} exposed_h2d_ms={exposed!r} "
           f"(missing/unwired counter = FAIL, spilled/hot must == 0)")

    # Clause 9: throughput bars
    thr = receipt.get("throughput") if isinstance(receipt.get("throughput"), dict) else {}
    p2p_matrix = _pick(receipt, ("p2p_matrix",), ("launch_b", "p2p"))
    ar_count = _pick(receipt, ("ar_count",), ("capacity", "ar_count"), ("launch_b", "capacity", "ar_count"))
    ar_num = _fnum(ar_count)
    decode_val = _fnum(thr.get("cap20_decode_tok_s") if mode == "cap" else thr.get("full_decode_tok_s"))
    if decode_val is None:
        decode_val = _fnum(thr.get("decode_tok_s"))
    pp256_val = _fnum(thr.get("pp256_tok_s"))
    pp1024_val = _fnum(thr.get("pp1024_tok_s"))
    c9_ok, c9_reason = True, ""
    try:
        bars = throughput_bars(phase_profile, bool(p2p_matrix) if p2p_matrix is not None else None,
                               int(ar_num) if ar_num is not None else None, mode)
    except ValueError as exc:
        bars = None
        c9_ok, c9_reason = False, f"clause9 throughput: {exc}"
    if bars is not None:
        if decode_val is None or decode_val < bars["decode_tok_s"]:
            c9_ok, c9_reason = False, (
                f"clause9 throughput ({phase_profile}, p2p_matrix={p2p_matrix!r}, mode={mode}): "
                f"decode_tok_s={decode_val!r} < bar {bars['decode_tok_s']!r}")
        elif bars["pp256_tok_s"] is not None and (pp256_val is None or pp256_val < bars["pp256_tok_s"]):
            c9_ok, c9_reason = False, (
                f"clause9 throughput ({phase_profile}, p2p_matrix={p2p_matrix!r}, mode={mode}): "
                f"pp256_tok_s={pp256_val!r} < bar {bars['pp256_tok_s']!r}")
        elif pp1024_val is None or pp1024_val < bars["pp1024_tok_s"]:
            c9_ok, c9_reason = False, (
                f"clause9 throughput ({phase_profile}, p2p_matrix={p2p_matrix!r}, mode={mode}): "
                f"pp1024_tok_s={pp1024_val!r} < bar {bars['pp1024_tok_s']!r}")
    clause("clause9_throughput", c9_ok, c9_reason or "clause9 throughput FAILED")

    receipt["clause_results"] = results
    receipt["failure_reasons"] = reasons
    receipt["ok"] = len(reasons) == 0
    return bool(receipt["ok"])


def format_impossible_entry(receipt: dict, diagnosis: str = "model-ceiling",
                            goal: str = "", next_try: str = "") -> str:
    if diagnosis not in IMPOSSIBLE_DIAGNOSES:
        raise ValueError(f"diagnosis must be one of {IMPOSSIBLE_DIAGNOSES}, got {diagnosis!r}")
    failing = receipt.get("failure_reasons") or []
    if not failing:
        cr = receipt.get("clause_results") or {}
        failing = [k for k, v in cr.items() if not v] or ["unknown failing check"]
    model = receipt.get("model") or receipt.get("oracle_model") or "unknown-model"
    phase = receipt.get("phase_profile", "unknown")
    receipt_path = receipt.get("receipt_path") or receipt.get("_receipt_path") or "<receipt path unknown>"
    residual = receipt.get("nsys_residual_pct")
    residual_txt = (f"{residual}% (<= 5% required)" if isinstance(residual, (int, float))
                    else "unmeasured; rerun requires nsys <= 5% residual")
    goal_txt = goal or f"9-clause qualification PASS ({phase})"
    next_txt = next_try or "rerun only on check/code/model change (see Exact Failing Check)"
    return (
        f"## IMPOSSIBLE — {model}\n"
        f"- Status: FAIL (receipt ok=False, phase_profile={phase})\n"
        f"- Diagnosis: {diagnosis}\n"
        f"- Model/Harness: {model} / verify_e2e.py\n"
        f"- Goal: {goal_txt}\n"
        f"- Exact Failing Check + Receipt Path: {'; '.join(str(f) for f in failing)} | receipt: {receipt_path}\n"
        f"- nsys <= 5% residual: {residual_txt}\n"
        f"- Next Time Try: {next_txt}\n"
    )


def append_impossible_entry(path, receipt: dict, diagnosis: str = "model-ceiling",
                            goal: str = "", next_try: str = "") -> str:
    """Append a structured IMPOSSIBLE.md entry. Called only on qualification
    failure; never pre-seeded and a no-op for passing receipts."""
    if receipt.get("ok") is True:
        return ""
    entry = format_impossible_entry(receipt, diagnosis=diagnosis, goal=goal, next_try=next_try)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(entry + "\n")
    return entry


def _diagnose_failure(receipt: dict) -> str:
    reasons = " ".join(receipt.get("failure_reasons") or [])
    if "missing" in reasons or "unwired" in reasons:
        return "missing-check"
    if "clause9" in reasons:
        return "model-ceiling"
    return "underspecified"


def write_receipt(path: str, receipt: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, separators=(",", ":"), ensure_ascii=False)
    p.write_text(text + "\n", encoding="utf-8")


def _roofline_constants() -> dict:
    return {
        "dual_gddr6_gb_s": ROOF_DUAL_GDDR6_GB_S,
        "dual_fp16_tflops": ROOF_DUAL_FP16_TFLOPS,
        "pcie_gen3_gb_s": ROOF_PCIE_GEN3_GB_S,
        "local_teardown_bar_mib": LOCAL_BAR_MIB,
    }


def parse_proc_io_rchar(text: str) -> int | None:
    for line in (text or "").splitlines():
        if line.startswith("rchar:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except Exception:
                return None
    return None


def _read_proc_rchar(pid) -> int | None:
    if not pid:
        return None
    try:
        return parse_proc_io_rchar(Path(f"/proc/{int(pid)}/io").read_text(errors="replace"))
    except Exception:
        return None


def open_gguf_fds_from_targets(targets) -> list:
    out = []
    for t in targets or []:
        s = str(t)
        if ".gguf" in s:
            out.append(s)
    return out


def read_proc_fd_targets(pid) -> list | None:
    if not pid:
        return None
    fd_dir = Path(f"/proc/{int(pid)}/fd")
    try:
        return [os.readlink(fd_dir / name) for name in os.listdir(fd_dir)]
    except Exception:
        return None


def gguf_fd_is_closed(pid) -> bool:
    targets = read_proc_fd_targets(pid)
    if targets is None:
        return False
    return len(open_gguf_fds_from_targets(targets)) == 0


def main(argv=None):
    args = parse_args(argv)
    hw_cfg = load_hardware_config(args.hardware_config or None)
    ring_min = hw_cfg.get("ring_min_mib")
    if isinstance(ring_min, (int, float)) and args.ring_mib < float(ring_min):
        fail(f"--ring-mib {args.ring_mib} below hardware ring_min_mib {ring_min}")
    pin_hard = hw_cfg.get("pinned_hard_cap_mib")
    if isinstance(pin_hard, (int, float)) and args.ring_mib > float(pin_hard):
        fail(f"--ring-mib {args.ring_mib} exceeds pinned_hard_cap_mib {pin_hard}")
    oracle = find_oracle(args)
    baseline_key, baseline = pick_baseline(oracle, args.mode)
    if not args.obs_dir:
        args.obs_dir = tempfile.mkdtemp(prefix="t4x2_verify_e2e_")
    os.makedirs(args.obs_dir, exist_ok=True)
    out_path = args.out or os.path.join(args.obs_dir, "receipt.json")
    cand_cap = candidate_cap_mib(args)
    physics = load_model_physics(args, oracle)

    launch_a = resolve_launch(args, oracle, args.obs_dir, cap_mib=0)
    launch_b = resolve_launch(args, oracle, args.obs_dir, cap_mib=cand_cap)
    launches = {"A": launch_a, "B": launch_b}

    receipt = {
        "schema": "t4x2_verify_e2e_receipt_v1",
        "model": args.model,
        "architecture": oracle["data"].get("architecture"),
        "oracle_path": oracle["path"],
        "oracle_model": oracle["data"].get("model"),
        "oracle_sha256": oracle["data"].get("model_sha256"),
        "mode": args.mode,
        "phase_profile": args.phase_profile,
        "hardware_config": {k: hw_cfg.get(k) for k in (
            "vram_per_gpu_mib", "vram_safety_headroom_mib", "safety_ceiling_mib",
            "engine_cap20_guard_mib", "ring_min_mib", "pinned_hard_cap_mib",
            "host_ram_ceiling_mib", "host_ram_headroom_mib")},
        "p2p_matrix": bool(launch_b.get("p2p")),
        "ar_count": (launch_b.get("capacity", {}).get("ar_count")
                     or launch_b.get("capacity", {}).get("allreduce_count")
                     or oracle["data"].get("ar_count")),
        "baseline_key": baseline_key,
        "dry_run": bool(args.dry_run),
        "config": {
            "backend": args.backend,
            "backend_a": args.backend_a,
            "model_path": args.model_path,
            "ring_mib": args.ring_mib,
            "t4x2_tp_cache": int(getattr(args, "t4x2_tp_cache", 1) or 0),
            "cap_vram_mib_a": 0,
            "cap_vram_mib_b": cand_cap,
            "p2p": args.p2p,
            "repeats": args.repeats,
            "pp_lengths": args.pp_lengths,
            "tg_tokens": args.tg_tokens,
            "dump_layer": args.dump_layer,
            "dump_layer_ref": args.dump_layer_ref,
            "launch_a": launch_a,
            "launch_b": launch_b,
        },
        "model_physics": physics,
        "roofline_constants": _roofline_constants(),
        "checks": {},
        "failures": [],
    }

    if args.dry_run:
        dump_check = collect_layer_dumps(args, args.obs_dir, [])
        if args.dump_layer and not dump_check["pass"]:
            receipt["failures"].extend(dump_check["failures"])
        receipt["dump_layer"] = dump_check
        step_path = write_step_profiles(args.obs_dir, [])
        receipt["step_profiles"] = {
            "path": step_path, "count": 0, "written": True, "records": [],
        }
        receipt["roofline"] = {
            "constants": _roofline_constants(),
            "model_physics": physics,
            "phase_metrics": {},
        }
        receipt["checks"] = {
            "dry_run": True,
            "oracle_loaded": True,
            "launch_resolved": True,
            "dump_layer": bool(dump_check["pass"]),
            "step_profiles_written": os.path.exists(step_path),
        }
        receipt["receipt_path"] = out_path
        evaluate_receipt_ok(receipt, hw_cfg, args.phase_profile)
        write_receipt(out_path, receipt)
        print(f"verify_e2e: dry-run ok={receipt['ok']} oracle={oracle['path']} receipt={out_path}")
        return 0 if receipt["ok"] else 1

    if not args.backend:
        fail("--backend <path-to-t4x2-llama-server> is required for live E2E runs")
    for label, path in (("A", args.backend_a), ("B", args.backend)):
        if not path or not os.access(path, os.X_OK):
            fail(f"--backend{'' if label == 'B' else '-a'} is not executable: {path}")

    cg_start = read_cgroup()
    gpu = GpuMonitor(args.allow_no_gpu)
    gpu.start()
    obs_a = os.path.join(args.obs_dir, "backend_a")
    obs_b = os.path.join(args.obs_dir, "backend_b")
    os.makedirs(obs_a, exist_ok=True)
    os.makedirs(obs_b, exist_ok=True)
    daemons = {}
    parsed_by_label = {}
    failures = []
    rchar_boot = None
    rchar_end = None
    gguf_fd_closed_live = False
    gguf_open_targets = None
    parity = {"mode": args.mode, "max_abs_limit": FULL_MAX_ABS_LOGP if args.mode == "full" else CAP_MAX_ABS_LOGP,
              "prompts": [], "pass": False, "failures": ["not run"]}
    bench = {"order": interleaved_order(args.repeats), "repeats": args.repeats, "cases": {},
             "pp": {}, "tg": {}, "pass": False, "failures": ["not run"]}
    try:
        daemons["B"] = BackendDaemon("B", args.backend, launch_b, cand_cap, args, obs_b)
        daemons["A"] = BackendDaemon("A", args.backend_a, launch_a, 0, args, obs_a)
        daemons["B"].start()
        daemons["A"].start()
        rchar_boot = _read_proc_rchar(daemons["B"].proc.pid if daemons["B"].proc else None)
        _bpid = daemons["B"].proc.pid if daemons["B"].proc else None
        gguf_open_targets = open_gguf_fds_from_targets(read_proc_fd_targets(_bpid) or [])
        gguf_fd_closed_live = bool(_bpid) and len(gguf_open_targets) == 0
        parity = run_parity(args, daemons["B"], baseline)
        failures.extend(parity["failures"])
        bench = run_bench(args, daemons, baseline, args.obs_dir)
        failures.extend(bench["failures"])
    except BackendStartError as exc:
        failures.append(f"backend startup failed: {exc}")
    except Exception as exc:  # keep receipt write + teardown on unexpected errors
        failures.append(f"harness exception: {type(exc).__name__}: {exc}")
    finally:
        if daemons.get("B") is not None and daemons["B"].proc is not None:
            rchar_end = _read_proc_rchar(daemons["B"].proc.pid)
        for label in ("B", "A"):
            d = daemons.get(label)
            if d is not None:
                try:
                    parsed_by_label[label] = d.shutdown()
                except Exception as exc:
                    failures.append(f"daemon {label} shutdown failed: {exc}")
        gpu.stop()
    time.sleep(0.5)
    post_gpu = gpu.query()
    cg_end = read_cgroup()

    b_parsed = parsed_by_label.get("B") or parse_backend_output("")
    a_parsed = parsed_by_label.get("A") or parse_backend_output("")
    all_moe = list(b_parsed.get("moe", []))
    required_moe = _launch_has_spill(launch_b)
    if not all_moe and required_moe:
        failures.append("no T4X2_OBS_MOE telemetry lines captured from candidate backend with spilled routed experts")

    moe_summary = {
        "present": len(all_moe) > 0,
        "lines": len(all_moe),
        "candidate_has_spill": bool(required_moe),
        "required": bool(required_moe),
        "reference_lines": len(a_parsed.get("moe", [])),
    }
    if all_moe:
        last_raw = all_moe[-1]
        moe_summary["counters_wired"] = all(
            k in last_raw and last_raw.get(k) is not None
            for k in ("sync_counter", "graph_recapture_count",
                      "spilled_expert_cpu_fallback_count", "hot_eviction_on_miss_count",
                      "exposed_h2d_ms"))
        norm = normalize_moe_record(last_raw)
        moe_summary.update(norm)
        moe_summary["counters_wired"] = bool(moe_summary.get("counters_wired"))
        nominal = norm["nominal_h2d_ms_at_roof"]
        exposed = norm["exposed_pcie_h2d_ms"]
        if nominal > 0:
            le20 = exposed <= 0.20 * nominal + 1e-9
            moe_summary["exposed_le_20pct_of_nominal"] = le20
            if not le20:
                failures.append(
                    f"exposed_h2d_ms {exposed} exceeds 20% of nominal H2D {nominal:.4f} ms")
        else:
            moe_summary["exposed_le_20pct_of_nominal"] = True
    receipt["moe_telemetry"] = moe_summary

    phase_tok_s, phase_elapsed_s = bench_phase_metrics(args, bench)
    step_records = build_step_profiles(
        all_moe, phase_tok_s, physics, phase_elapsed_s,
        source="candidate_B:llama-server_log:T4X2_OBS_MOE")
    step_path = write_step_profiles(args.obs_dir, step_records)
    receipt["step_profiles"] = {
        "path": step_path,
        "count": len(step_records),
        "written": os.path.exists(step_path),
        "phase_tok_s": phase_tok_s,
        "phase_elapsed_s": phase_elapsed_s,
        "records": step_records,
    }
    receipt["roofline"] = {
        "constants": _roofline_constants(),
        "model_physics": physics,
        "phase_metrics": {rec["phase"]: rec["roofline"] for rec in step_records},
    }

    backend_dumps = list(b_parsed.get("dump_layers", [])) + list(a_parsed.get("dump_layers", []))
    dump_check = collect_layer_dumps(args, args.obs_dir, backend_dumps)
    failures.extend(dump_check["failures"])

    gpu_check = gpu_teardown_check(gpu, post_gpu, args.allow_no_gpu)
    if not gpu_check["pass"]:
        failures.append(
            f"nvidia-smi/teardown gate failed: {gpu_check.get('error') or gpu_check['post_teardown_mib']}")

    oom_ok = cgroup_oom_ok(cg_end, args.allow_no_gpu)
    if not oom_ok:
        failures.append(f"cgroup oom_kill != 0 or cgroup unavailable: {cg_end.get('events')}")
    ps_check = ps_clean_check(args.backend)
    if ps_check["available"] and not ps_check["clean"]:
        failures.append(f"lingering processes after teardown: {ps_check['offenders']}")

    peaks = [v for v in (cg_start.get("memory_peak"), cg_end.get("memory_peak")) if v is not None]
    def _bench_median(cid):
        rec = (bench.get("cases") or {}).get(cid) or {}
        summ = (rec.get("summary") or {}).get("B") or {}
        v = summ.get("median_tok_s")
        return float(v) if isinstance(v, (int, float)) else None
    _tg_case = f"tg_n{max(args.tg_tokens)}" if args.tg_tokens else None
    _decode = _bench_median(_tg_case)
    _capacity_b = launch_b.get("capacity") or {}
    _ledger_raw = (_capacity_b.get("ledger_mib") or _capacity_b.get("per_gpu_ledger_mib")
                   or _capacity_b.get("vram_ledger_mib"))
    _ledger = _gpu_list(_ledger_raw) if _ledger_raw is not None else None
    if isinstance(_ledger_raw, dict) and _ledger is None:
        _ledger = None
    receipt.update({
        "parity": parity,
        "dump_layer": dump_check,
        "benchmark": bench,
        "backend_logs": {label: d.log_path.as_posix() for label, d in daemons.items()},
        "cgroup": {
            "start": cg_start,
            "end": cg_end,
            "memory_current": cg_end.get("memory_current"),
            "memory_peak": max(peaks) if peaks else None,
            "anon_mib": (float(cg_end["anon"]) / 1048576.0 if isinstance(cg_end.get("anon"), (int, float)) else None),
            "file_mib": (float(cg_end["file"]) / 1048576.0 if isinstance(cg_end.get("file"), (int, float)) else None),
            "memory_peak_mib": (max(peaks) / 1048576.0 if peaks else None),
            "oom_kill": cg_end.get("oom_kill"),
            "oom_kill_zero": bool(oom_ok),
        },
        "gguf_fd_closed": bool(gguf_fd_closed_live and moe_summary.get("gguf_fd_closed") is not False),
        "gguf_fd_scan": {"open_gguf_targets": gguf_open_targets},
        "gguf_post_boot_read_bytes": moe_summary.get("gguf_post_boot_read_bytes"),
        "rchar_delta": (rchar_end - rchar_boot) if (rchar_boot is not None and rchar_end is not None) else None,
        "vram_peak_mib": _gpu_list(gpu_check.get("peak_mib")),
        "ledger_mib": _ledger,
        "pinned_mib": moe_summary.get("pinned_mib"),
        "teardown_vram_mib": _gpu_list(gpu_check.get("post_teardown_mib")),
        "meta_split1_syncs": moe_summary.get("meta_split1_syncs"),
        "host_call_overhead_pct": moe_summary.get("host_call_overhead_pct"),
        "host_call_us_per_layer": moe_summary.get("host_call_us_per_layer"),
        "counters_wired": bool(moe_summary.get("counters_wired")),
        "throughput": {
            "full_decode_tok_s": _decode if args.mode == "full" else None,
            "cap20_decode_tok_s": _decode if args.mode == "cap" else None,
            "decode_tok_s": _decode,
            "pp256_tok_s": _bench_median("pp_m256"),
            "pp1024_tok_s": _bench_median("pp_m1024"),
        },
        "receipt_path": out_path,
        "nvidia_smi": gpu_check,
        "ps": ps_check,
        "checks": {
            "parity_64_exact": bool(parity["pass"]),
            "parity_logprob_bound": all(p.get("logprob_ok") for p in parity["prompts"])
            if parity["prompts"] else False,
            "dump_layer": bool(dump_check["pass"]),
            "benchmark": bool(bench["pass"]),
            "moe_telemetry_present": bool(all_moe),
            "moe_telemetry_required": bool(required_moe),
            "step_profiles_written": os.path.exists(step_path),
            "roofline_present": bool(step_records),
            "cgroup_oom_kill_zero": bool(oom_ok),
            "nvidia_smi_teardown_le_256_mib": bool(gpu_check["pass"]),
            "teardown_at_target_0_0": bool(gpu_check.get("at_target_0_0")),
            "ps_clean": bool(ps_check["clean"]),
        },
        "failures": failures,
    })
    evaluate_receipt_ok(receipt, hw_cfg, args.phase_profile)
    failures = list(receipt.get("failure_reasons") or []) or failures
    receipt["failures"] = failures
    if not receipt["ok"]:
        append_impossible_entry(Path(args.obs_dir) / "IMPOSSIBLE.md", receipt,
                                diagnosis=_diagnose_failure(receipt))
    write_receipt(out_path, receipt)
    print(f"verify_e2e: ok={receipt['ok']} parity_pass={parity['pass']} "
          f"bench_pass={bench['pass']} teardown_pass={gpu_check['pass']} "
          f"oom_kill={cg_end.get('oom_kill')} step_profiles={len(step_records)} receipt={out_path}")
    if failures:
        for f in failures[:10]:
            print(f"verify_e2e: FAIL: {f}", file=sys.stderr)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
