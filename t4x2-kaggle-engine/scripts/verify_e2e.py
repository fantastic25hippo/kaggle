#!/usr/bin/env python3
"""Kaggle 2xT4 E2E benchmark & parity runner for t4x2-kaggle-engine.

Supports interleaved n>=3 A/B/A benchmarks, greedy 64-token parity against
oracles/*.json (full max_abs<=0.02 / 20 GiB cap <=0.10), --dump-layer checks,
pp (M=256/1024 + oracle prompts) and tg (64/256 tokens) measurements,
T4X2_OBS_MOE telemetry parsing, cgroup/nvidia-smi/ps/teardown gates, and a
compact JSON receipt.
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
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = SCRIPT_DIR.parent
DEFAULT_ORACLE_DIR = ENGINE_DIR / "oracles"
LOCAL_BAR_MIB = 256.0
H2D_BW_BYTES_PER_SEC = 12.34e9
FULL_MAX_ABS_LOGP = 0.02
CAP_MAX_ABS_LOGP = 0.10
DUMP_REL_L2_LIMIT = 1e-2
DUMP_MAX_ABS_LIMIT_SPILLED = 5e-2
DUMP_MAX_ABS_LIMIT_RESIDENT = 1e-3


def fail(msg: str, code: int = 2) -> "NoReturn":
    print(f"verify_e2e: {msg}", file=sys.stderr)
    raise SystemExit(code)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="t4x2-kaggle-engine Kaggle 2xT4 E2E benchmark & parity harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--backend", default="", help="path to patched t4x2-llama-server / llama-server")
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
    p.add_argument("--p2p", choices=["auto", "on", "off"], default="auto", help="P2P transport mode")
    p.add_argument("--repeats", type=int, default=3, help="interleaved A/B/A repeat count (must be >=3)")
    p.add_argument("--pp-lengths", type=int, nargs="+", default=[256, 1024], help="pp M lengths")
    p.add_argument("--tg-tokens", type=int, nargs="+", default=[64, 256], help="tg generation lengths")
    p.add_argument("--dump-layer", default="", help="dump-layer file/dir to validate (non-finite + L2/max_abs)")
    p.add_argument("--moe-cache-mib", type=int, default=0, help="override computed --moe-cache-size MiB")
    p.add_argument("--split-mode", choices=["auto", "tensor", "layer"], default="auto")
    p.add_argument("--backend-arg", action="append", default=[], help="extra backend argv (repeatable)")
    p.add_argument("--timeout", type=float, default=900.0, help="per-backend-call timeout seconds")
    p.add_argument("--allow-no-gpu", action="store_true", help="skip nvidia-smi requirement (local/CPU dry runs)")
    p.add_argument("--dry-run", action="store_true", help="validate config/oracle and emit receipt without spawning backend")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.repeats < 3:
        fail(f"--repeats must be >= 3 for interleaved A/B/A (got {args.repeats})")
    if args.ring_mib <= 0 or args.ring_mib > 3072:
        fail(f"--ring-mib must be in 1..3072 (got {args.ring_mib})")
    if args.cap_vram_mib < 0 or args.cap_vram_mib > 30720:
        fail(f"--cap-vram-mib invalid: {args.cap_vram_mib}")
    if args.dry_run:
        args.allow_no_gpu = True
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
    if mode == "cap":
        for key in ("baseline_20gib_cap_40pct_spill", "baseline_cpu_spillover", "baseline_full_vram"):
            if isinstance(data.get(key), dict) and data[key].get("prompts"):
                return key, data[key]
    for key in ("baseline_full_vram", "baseline_cpu_spillover", "baseline_20gib_cap_40pct_spill"):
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
                rel = parts[2].strip()
                cur = root / rel.lstrip("/")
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
            timeout=10.0,
        )
        if rc != 0:
            return {}
        res = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                idx = int(parts[0])
                res[idx] = {"used_mib": float(parts[1]), "total_mib": float(parts[2])}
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
        # Exclude the ps command itself / shell wrappers that mention markers in argv.
        if comm == "ps" or comm == "bash" or comm == "sh":
            continue
        if comm in markers or any(m in args_line.split() for m in markers if m.startswith("llama") or m.startswith("t4x2")):
            offenders.append({"pid": pid, "comm": comm, "args": args_line[:160]})
    return {"available": True, "offenders": offenders, "clean": len(offenders) == 0}


# ---------------- backend output parsing ----------------
_TIMING_PP = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens.*?([0-9.]+)\s*tokens per second")
_TIMING_TG = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*runs.*?([0-9.]+)\s*tokens per second")
_TOKEN_LINE = re.compile(r"T4X2_TOKEN\s+(\{.*\}|id\s*=\s*(\d+).*?logprob\s*=\s*([-+0-9.eE]+))")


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
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "T4X2_OBS_MOE" in line:
            idx = line.find("{", line.find("T4X2_OBS_MOE"))
            if idx >= 0:
                try:
                    obj = json.loads(line[idx:])
                    parsed["moe"].append(obj)
                except Exception:
                    pass
        if "T4X2_PARITY_JSON" in line or "T4X2_TOKENS" in line or "T4X2_STEP_JSON" in line:
            idx = line.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(line[idx:])
                    for k in ("generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s",
                              "prompt_ms", "predicted_ms", "prompt_token_count", "generated_token_count"):
                        if k in obj:
                            parsed[k] = obj[k]
                except Exception:
                    pass
        if "T4X2_LAYER_TAP" in line:
            idx = line.find("{")
            if idx >= 0:
                try:
                    parsed["dump_layers"].append(json.loads(line[idx:]))
                except Exception:
                    pass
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
            try:
                obj = json.loads(line)
                for k in ("generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s",
                          "prompt_ms", "predicted_ms"):
                    if k in obj:
                        parsed[k] = obj[k]
            except Exception:
                pass
    return parsed


def extract_moe_snapshot(moe_lines: list) -> dict:
    if not moe_lines:
        return {"present": False}
    last = moe_lines[-1]
    per_gpu = last.get("per_gpu_hit_pct", [0.0, 0.0])
    if not isinstance(per_gpu, list):
        per_gpu = [0.0, 0.0]
    while len(per_gpu) < 2:
        per_gpu.append(0.0)
    miss = int(last.get("h2d_miss_bytes", 0))
    exposed = float(last.get("exposed_h2d_ms", 0.0))
    nominal = miss / H2D_BW_BYTES_PER_SEC * 1000.0
    return {
        "present": True,
        "lines": len(moe_lines),
        "global_hit_count": int(last.get("global_hit_count", 0)),
        "global_hit_bytes": int(last.get("global_hit_bytes", 0)),
        "global_hit_pct_bytes": float(last.get("global_hit_pct_bytes", 0.0)),
        "local_per_gpu_hit_pct": [float(per_gpu[0]), float(per_gpu[1])],
        "h2d_miss_bytes": miss,
        "exposed_h2d_ms": exposed,
        "hidden_h2d_ms_nominal": max(0.0, nominal - exposed),
    }


# ---------------- engine plan / launch args ----------------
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
           "--p2p", args.p2p, "--profile", "step"]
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
    return {
        "launch_args": list(mem.get("launch_args", [])),
        "env": env,
        "split_mode": mem.get("split_mode", "layer"),
        "moe_cache_mib": int(mem.get("moe_cache_mib", 0)),
        "p2p": bool(mem.get("p2p_matrix", False)),
        "capacity": mem.get("capacity", {}),
        "source": "t4x2-engine",
    }


def resolve_launch(args, oracle: dict, obs_dir: str, cap_mib: int | None = None) -> dict:
    plan = engine_plan_launch(args, oracle, obs_dir, cap_mib=cap_mib)
    model_ref = args.model_path or str(oracle["data"].get("model_filename", "model.gguf"))
    if plan is not None:
        if args.moe_cache_mib > 0:
            plan["launch_args"] = _replace_flag(plan["launch_args"], "--moe-cache-size", str(args.moe_cache_mib))
            plan["moe_cache_mib"] = args.moe_cache_mib
        if args.split_mode != "auto":
            plan["launch_args"] = _replace_flag(plan["launch_args"], "--split-mode", args.split_mode)
            plan["split_mode"] = args.split_mode
        if len(plan["launch_args"]) < 2 or plan["launch_args"][0] != "-m":
            plan["launch_args"] = ["-m", model_ref] + plan["launch_args"]
        else:
            plan["launch_args"][1] = model_ref
        return plan
    p2p = args.p2p == "on"
    split = args.split_mode if args.split_mode != "auto" else ("tensor" if p2p else "layer")
    mib = args.moe_cache_mib
    if mib <= 0:
        if getattr(args, "dry_run", False):
            mib = 1024
        else:
            fail("live run needs --t4x2-engine for computed --moe-cache-size or explicit --moe-cache-mib")
    return {
        "launch_args": ["-m", model_ref, "--split-mode", split, "--moe-cache-size", str(mib),
                        "--moe-cache-cpu-share", "0", "-c", "4096", "-ngl", "99"],
        "env": {},
        "split_mode": split,
        "moe_cache_mib": mib,
        "p2p": p2p,
        "capacity": {},
        "source": "args",
    }


def _replace_flag(argv: list, flag: str, value: str) -> list:
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag and i + 1 < len(out):
            out[i + 1] = value
            return out
    out.extend([flag, value])
    return out


# ---------------- backend execution ----------------
def backend_env(args, launch: dict, cap_mib: int, obs_subdir: str) -> dict:
    env = os.environ.copy()
    env.update({k: str(v) for k, v in launch.get("env", {}).items()})
    env["T4X2_OBS_DIR"] = obs_subdir
    env["T4X2_OBS_LEVEL"] = "step"
    env["T4X2_MOE_CACHE_ENABLE"] = "1"
    env["T4X2_RING_MIB"] = str(args.ring_mib)
    env["T4X2_DONTNEED"] = "1"
    if cap_mib > 0:
        env["T4X2_VRAM_CAP_MIB"] = str(cap_mib)
    else:
        env.pop("T4X2_VRAM_CAP_MIB", None)
    if launch.get("p2p"):
        env["NCCL_P2P_LEVEL"] = "SYS"
        env["NCCL_SHM_DISABLE"] = "1"
    return env


def run_backend_once(args, launch: dict, cap_mib: int, prompt: str, n_predict: int,
                     obs_subdir: str, extra_args: list | None = None) -> dict:
    os.makedirs(obs_subdir, exist_ok=True)
    env = backend_env(args, launch, cap_mib, obs_subdir)
    cmd = [args.backend] + list(launch.get("launch_args", []))
    cmd += ["-p", prompt, "-n", str(n_predict), "--temp", "0", "--top-k", "1",
            "--seed", "42", "--min-p", "0", "--top-p", "1", "--repeat-penalty", "1"]
    if extra_args:
        cmd += list(extra_args)
    cmd += list(args.backend_arg)
    t0 = time.monotonic()
    timed_out = False
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=args.timeout)
        rc, out, err = cp.returncode, cp.stdout, cp.stderr
    except subprocess.TimeoutExpired as exc:
        rc, out, err = 124, (exc.stdout or ""), (exc.stderr or "")
        timed_out = True
    except FileNotFoundError:
        rc, out, err = 127, "", f"backend not found: {args.backend}"
    except Exception as exc:
        rc, out, err = 1, "", str(exc)
    elapsed = time.monotonic() - t0
    combined = (out or "") + ("\n" if out and err else "") + (err or "")
    parsed = parse_backend_output(combined)
    if parsed["tg_tok_s"] is None and n_predict > 1 and elapsed > 0:
        gen = parsed["generated_token_ids"]
        n = len(gen) if gen else parsed["generated_token_count"]
        if n:
            parsed["tg_tok_s"] = float(n) / elapsed
    if parsed["pp_tok_s"] is None and parsed["prompt_ms"] and parsed["prompt_token_count"]:
        parsed["pp_tok_s"] = 1000.0 * parsed["prompt_token_count"] / parsed["prompt_ms"]
    if args.verbose and combined:
        print(combined, end="" if combined.endswith("\n") else "\n", file=sys.stderr)
    return {"returncode": rc, "timed_out": timed_out, "elapsed_s": elapsed,
            "parsed": parsed, "stderr_tail": (err or "")[-400:]}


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


def collect_layer_dumps(args, obs_dir: str, backend_parsed: list) -> dict:
    candidates = []
    if args.dump_layer:
        p = Path(args.dump_layer)
        if p.is_dir():
            candidates.extend(sorted(p.glob("*")))
        elif p.exists():
            candidates.append(p)
    for root, _, files in os.walk(obs_dir):
        for fn in files:
            if "dump" in fn.lower() or "layer_tap" in fn.lower() or fn.endswith(".tap"):
                candidates.append(Path(root) / fn)
    seen = set()
    results = []
    failures = []
    for obj in backend_parsed:
        if isinstance(obj, dict):
            results.append(obj)
    for path in candidates:
        if not path.is_file() or str(path.resolve()) in seen:
            continue
        seen.add(str(path.resolve()))
        try:
            text = path.read_text(errors="replace")
        except Exception:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                results.append(json.loads(line))
            except Exception:
                continue
    for obj in results:
        nan = int(obj.get("nan_count", 0))
        inf = int(obj.get("inf_count", 0))
        if nan != 0 or inf != 0:
            failures.append(f"non-finite dump: nan={nan} inf={inf}")
        rel = obj.get("relative_L2", obj.get("relative_l2"))
        if rel is not None and (not math.isfinite(float(rel)) or float(rel) > DUMP_REL_L2_LIMIT):
            failures.append(f"dump relative_L2 breach: {rel} > {DUMP_REL_L2_LIMIT}")
        mad = obj.get("max_abs_diff", obj.get("max_abs"))
        residency = str(obj.get("residency", "spilled")).lower()
        limit = DUMP_MAX_ABS_LIMIT_RESIDENT if residency == "resident" else DUMP_MAX_ABS_LIMIT_SPILLED
        if "max_abs_limit" in obj and obj["max_abs_limit"] is not None:
            limit = float(obj["max_abs_limit"])
        if mad is not None and "max_abs_diff" in obj:
            if not math.isfinite(float(mad)) or float(mad) > limit:
                failures.append(f"dump max_abs_diff breach: {mad} > {limit}")
        if obj.get("ok") is False:
            failures.append(f"dump ok=false: {obj.get('error', '')}")
    if args.dump_layer and not results:
        failures.append("--dump-layer specified but no layer dump found")
    return {"checked": len(results), "failures": failures, "pass": len(failures) == 0,
            "samples": results[-3:]}


# ---------------- eligibility / parity / benchmark ----------------
def candidate_cap_mib(args) -> int:
    if args.cap_vram_mib:
        return args.cap_vram_mib
    return 20000 if args.mode == "cap" else 0


def run_parity(args, launch: dict, cap_mib: int, baseline: dict, obs_dir: str,
               all_parsed: list) -> dict:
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
        r = run_backend_once(args, launch, cap_mib, str(p.get("prompt_text", "")), n_predict,
                             os.path.join(obs_dir, f"parity_{pid}"))
        all_parsed.append(r)
        parsed = r["parsed"]
        actual_ids = [int(x) for x in parsed.get("generated_token_ids", [])]
        actual_lp = [float(x) for x in parsed.get("chosen_logprobs", [])]
        if len(actual_ids) > len(expected_ids):
            actual_ids = actual_ids[-len(expected_ids):]
        if len(actual_lp) > len(expected_lp):
            actual_lp = actual_lp[-len(expected_lp):]
        matched = sum(1 for a, b in zip(actual_ids, expected_ids) if a == b)
        exact = len(actual_ids) == len(expected_ids) and actual_ids == expected_ids
        max_abs = None
        lp_ok = False
        if expected_lp:
            if len(actual_lp) == len(expected_lp):
                max_abs = max(abs(a - b) for a, b in zip(actual_lp, expected_lp))
                lp_ok = math.isfinite(max_abs) and max_abs <= limit
            else:
                failures.append(f"parity {pid}: chosen_logprobs count {len(actual_lp)} != {len(expected_lp)}")
        else:
            lp_ok = True
        run_failures = []
        if r["returncode"] != 0:
            run_failures.append(f"backend rc={r['returncode']}")
        if not exact:
            run_failures.append(f"token ids mismatch {matched}/{len(expected_ids)} (got {len(actual_ids)})")
        if expected_lp and not lp_ok:
            run_failures.append(f"chosen logprob max_abs {max_abs} > {limit}")
        if expected_lp and max_abs is None:
            run_failures.append("missing chosen logprobs")
        ok = len(run_failures) == 0
        if not ok:
            failures.extend([f"parity {pid}: {f}" for f in run_failures])
        prompts_out.append({
            "id": pid,
            "expected_token_count": len(expected_ids),
            "matched_tokens": matched,
            "exact_token_match": exact,
            "expected_logprobs": len(expected_lp),
            "matched_logprobs": len(actual_lp),
            "max_abs_chosen_logprob_diff": max_abs,
            "max_abs_limit": limit,
            "logprob_ok": bool(lp_ok),
            "returncode": r["returncode"],
            "ok": ok,
            "failures": run_failures,
        })
    return {"mode": args.mode, "max_abs_limit": limit, "prompts": prompts_out,
            "pass": len(failures) == 0, "failures": failures}


def run_bench(args, launches: dict, caps: dict, baseline: dict, obs_dir: str,
              all_parsed: list) -> dict:
    cases = build_bench_cases(args, baseline)
    order = interleaved_order(args.repeats)
    case_results = {}
    failures = []
    for case in cases:
        per_label = {"A": [], "B": []}
        run_records = []
        for rep_idx, label in enumerate(order):
            launch = launches[label]
            cap_mib = caps[label]
            r = run_backend_once(args, launch, cap_mib, case["prompt"], case["n_predict"],
                                 os.path.join(obs_dir, f"bench_{case['id']}_{label}_{rep_idx}"))
            all_parsed.append(r)
            parsed = r["parsed"]
            metric = parsed.get("pp_tok_s") if case["kind"] == "pp" else parsed.get("tg_tok_s")
            if metric is None:
                elapsed = r.get("elapsed_s", 0.0)
                if case["kind"] == "pp" and elapsed > 0:
                    metric = float(case.get("target_m") or 0) / elapsed if case.get("target_m") else None
                elif case["kind"] == "tg" and elapsed > 0:
                    gen = len(parsed.get("generated_token_ids", [])) or case["n_predict"]
                    metric = float(gen) / elapsed
            ok = r["returncode"] == 0 and metric is not None and math.isfinite(float(metric))
            if not ok:
                failures.append(f"bench {case['id']} run {rep_idx}/{label}: rc={r['returncode']} metric={metric}")
            if metric is not None:
                per_label[label].append(float(metric))
            run_records.append({
                "index": rep_idx, "label": label, "cap_vram_mib": cap_mib,
                "tok_s": metric, "elapsed_s": round(r["elapsed_s"], 4),
                "returncode": r["returncode"], "ok": ok,
            })
        summary = {}
        for label in ("A", "B"):
            vals = per_label[label]
            if vals:
                summary[label] = {
                    "median_tok_s": statistics.median(vals),
                    "min_tok_s": min(vals), "max_tok_s": max(vals),
                    "n": len(vals),
                }
        if summary.get("A") and summary.get("B") and summary["A"]["median_tok_s"] > 0:
            summary["B_over_A"] = summary["B"]["median_tok_s"] / summary["A"]["median_tok_s"]
        case_results[case["id"]] = {
            "kind": case["kind"], "n_predict": case["n_predict"],
            "target_m": case["target_m"], "runs": run_records, "summary": summary,
        }
    pp_summary = {cid: rec["summary"] for cid, rec in case_results.items() if rec["kind"] == "pp"}
    tg_summary = {cid: rec["summary"] for cid, rec in case_results.items() if rec["kind"] == "tg"}
    return {"order": order, "repeats": args.repeats, "cases": case_results,
            "pp": pp_summary, "tg": tg_summary,
            "pass": len(failures) == 0, "failures": failures}


def gpu_teardown_check(gpu: GpuMonitor, post: dict, allow_no_gpu: bool) -> dict:
    if not gpu.available or not post:
        return {
            "available": gpu.available, "peak_mib": gpu.peak_mib,
            "samples": gpu.samples, "post_teardown_mib": {},
            "hard_bar_mib": LOCAL_BAR_MIB, "within_hard_bar": False,
            "at_target_0_0": False,
            "pass": bool(allow_no_gpu and not gpu.available),
            "error": "nvidia-smi unavailable" if not gpu.available else "no GPU telemetry",
        }
    post_mib = {str(idx): row["used_mib"] for idx, row in post.items()}
    peak = {str(idx): max(gpu.peak_mib.get(idx, 0.0), post[idx]["used_mib"]) for idx in post}
    within = all(v <= LOCAL_BAR_MIB for v in post_mib.values())
    at_target = all(v == 0.0 for v in post_mib.values()) if post_mib else False
    return {
        "available": True, "peak_mib": peak, "samples": gpu.samples,
        "post_teardown_mib": post_mib, "hard_bar_mib": LOCAL_BAR_MIB,
        "within_hard_bar": within, "at_target_0_0": at_target, "pass": within,
    }


def write_receipt(path: str, receipt: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, separators=(",", ":"), ensure_ascii=False)
    p.write_text(text + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    oracle = find_oracle(args)
    baseline_key, baseline = pick_baseline(oracle, args.mode)
    if not args.obs_dir:
        args.obs_dir = tempfile.mkdtemp(prefix="t4x2_verify_e2e_")
    os.makedirs(args.obs_dir, exist_ok=True)
    out_path = args.out or os.path.join(args.obs_dir, "receipt.json")
    cand_cap = candidate_cap_mib(args)

    launch_a = resolve_launch(args, oracle, args.obs_dir, cap_mib=0)
    launch_b = resolve_launch(args, oracle, args.obs_dir, cap_mib=cand_cap)
    launches = {"A": launch_a, "B": launch_b}
    caps = {"A": 0, "B": cand_cap}

    receipt = {
        "schema": "t4x2_verify_e2e_receipt_v1",
        "model": args.model,
        "architecture": oracle["data"].get("architecture"),
        "oracle_path": oracle["path"],
        "oracle_model": oracle["data"].get("model"),
        "oracle_sha256": oracle["data"].get("model_sha256"),
        "mode": args.mode,
        "baseline_key": baseline_key,
        "dry_run": bool(args.dry_run),
        "config": {
            "backend": args.backend,
            "model_path": args.model_path,
            "ring_mib": args.ring_mib,
            "cap_vram_mib_a": 0,
            "cap_vram_mib_b": cand_cap,
            "p2p": args.p2p,
            "repeats": args.repeats,
            "pp_lengths": args.pp_lengths,
            "tg_tokens": args.tg_tokens,
            "dump_layer": args.dump_layer,
            "launch_a": launch_a,
            "launch_b": launch_b,
        },
        "checks": {},
        "failures": [],
    }

    if args.dry_run:
        dump_check = collect_layer_dumps(args, args.obs_dir, [])
        if args.dump_layer and not dump_check["pass"]:
            receipt["failures"].extend(dump_check["failures"])
        receipt["dump_layer"] = dump_check
        receipt["checks"] = {
            "dry_run": True,
            "oracle_loaded": True,
            "launch_resolved": True,
            "dump_layer": dump_check["pass"],
        }
        receipt["ok"] = len(receipt["failures"]) == 0
        write_receipt(out_path, receipt)
        print(f"verify_e2e: dry-run ok={receipt['ok']} oracle={oracle['path']} receipt={out_path}")
        return 0 if receipt["ok"] else 1

    if not args.backend:
        fail("--backend <path-to-t4x2-llama-server> is required for live E2E runs")
    if not os.access(args.backend, os.X_OK):
        fail(f"--backend is not executable: {args.backend}")

    cg_start = read_cgroup()
    gpu = GpuMonitor(args.allow_no_gpu)
    gpu.start()
    all_parsed = []
    failures = []

    parity = run_parity(args, launch_b, cand_cap, baseline, args.obs_dir, all_parsed)
    failures.extend(parity["failures"])
    bench = run_bench(args, launches, caps, baseline, args.obs_dir, all_parsed)
    failures.extend(bench["failures"])

    gpu.stop()
    time.sleep(0.5)
    post_gpu = gpu.query()
    cg_end = read_cgroup()

    all_moe = []
    backend_dumps = []
    for r in all_parsed:
        all_moe.extend(r["parsed"].get("moe", []))
        backend_dumps.extend(r["parsed"].get("dump_layers", []))
    moe = extract_moe_snapshot(all_moe)
    if not moe.get("present"):
        failures.append("no T4X2_OBS_MOE telemetry lines parsed")
    else:
        nominal = moe["h2d_miss_bytes"] / H2D_BW_BYTES_PER_SEC * 1000.0
        moe["exposed_le_20pct_of_nominal"] = (moe["exposed_h2d_ms"] <= 0.20 * nominal + 1e-9) if nominal > 0 else True
        if not moe["exposed_le_20pct_of_nominal"]:
            failures.append(
                f"exposed_h2d_ms {moe['exposed_h2d_ms']} exceeds 20% of nominal H2D {nominal:.4f} ms")
        receipt["moe_telemetry"] = moe

    dump_check = collect_layer_dumps(args, args.obs_dir, backend_dumps)
    failures.extend(dump_check["failures"])

    gpu_check = gpu_teardown_check(gpu, post_gpu, args.allow_no_gpu)
    if not gpu_check["pass"]:
        failures.append(f"nvidia-smi/teardown gate failed: {gpu_check.get('error') or gpu_check['post_teardown_mib']}")

    oom_ok = cg_end.get("oom_kill") == 0 if cg_end.get("available") else bool(args.allow_no_gpu)
    if not oom_ok:
        failures.append(f"cgroup oom_kill != 0 or cgroup unavailable: {cg_end.get('events')}")
    ps_check = ps_clean_check(args.backend)
    if ps_check["available"] and not ps_check["clean"]:
        failures.append(f"lingering processes after teardown: {ps_check['offenders']}")

    receipt.update({
        "parity": parity,
        "dump_layer": dump_check,
        "benchmark": bench,
        "cgroup": {
            "start": cg_start, "end": cg_end,
            "memory_current": cg_end.get("memory_current"),
            "memory_peak": max(v for v in [cg_start.get("memory_peak"), cg_end.get("memory_peak")] if v is not None)
            if (cg_start.get("memory_peak") is not None or cg_end.get("memory_peak") is not None) else None,
            "oom_kill": cg_end.get("oom_kill"),
            "oom_kill_zero": bool(oom_ok),
        },
        "nvidia_smi": gpu_check,
        "ps": ps_check,
        "checks": {
            "parity_64_exact": bool(parity["pass"]),
            "parity_logprob_bound": all(p.get("logprob_ok") for p in parity["prompts"]) if parity["prompts"] else False,
            "dump_layer": bool(dump_check["pass"]),
            "benchmark": bool(bench["pass"]),
            "moe_telemetry": bool(moe.get("present")),
            "cgroup_oom_kill_zero": bool(oom_ok),
            "nvidia_smi_teardown_le_256_mib": bool(gpu_check["pass"]),
            "teardown_at_target_0_0": bool(gpu_check.get("at_target_0_0")),
            "ps_clean": bool(ps_check["clean"]),
        },
        "failures": failures,
        "ok": len(failures) == 0,
    })
    write_receipt(out_path, receipt)
    print(f"verify_e2e: ok={receipt['ok']} parity_pass={parity['pass']} "
          f"bench_pass={bench['pass']} teardown_pass={gpu_check['pass']} "
          f"oom_kill={cg_end.get('oom_kill')} receipt={out_path}")
    if failures:
        for f in failures[:10]:
            print(f"verify_e2e: FAIL: {f}", file=sys.stderr)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
