#!/usr/bin/env python3
"""Regression test for issue #70: greedy output must not depend on where the
KV cache lives.

Three server layouts, one cold server each, the same greedy requests
(temperature 0, seed 42):

  control_gpu_kv   whole KV cache on the GPU + expert pool      must be clean
  spill_p1_moeoff  single slot, KV partly hosted in RAM         must be clean
  spill_p2_pool    parallel 2, kv 0 on the GPU, pool on device  must be clean
                   (the original #70 repro)

The corruption is deterministic as soon as the [mem] line reports the GPU
holding less than the full cache, so every cell is gated on that line: a run
that never entered its regime is never a pass, it is reported inconclusive.

Standalone exit codes: 0 PASS | 1 FAIL (junk or stall while the regime gate
was met) | 2 setup error | 3 inconclusive. As pytest the cells skip without
the model, and an inconclusive run skips instead of failing.

Requires a machine that can hold the model and a 262144-token cache
(~125 GB RAM class), and the model directory set through the environment:

  AVALON_TEST_MODEL_DIR   snapshot dir with the model shards (also holds
                          moe-cache-ranking.bin next to the model, so the
                          server runs with it as the cwd)
  AVALON_TEST_MODEL       model file name in that dir
  AVALON_TEST_MMPROJ      mmproj file name in that dir
  AVALON_TEST_MTP         draft model, path relative to the model dir
  AVALON_TEST_FULL_KV_MIB full KV cache size on the device, MiB (gates)
  AVALON_TEST_BIN         llama-server binary (default: llama-server)
  AVALON_TEST_PORT        server port (default: PORT + 20, PORT = suite base)
  AVALON_TEST_OUTDIR      where to write the cell verdicts and server logs
  DECODE400_CAP           streaming probe cap in seconds (default 120)
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

try:
    import pytest
except ModuleNotFoundError:
    pytest = None  # the script still runs standalone without pytest

MODEL_DIR = os.environ.get("AVALON_TEST_MODEL_DIR", "")
MODEL = os.environ.get("AVALON_TEST_MODEL", "Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf")
MMPROJ = os.environ.get("AVALON_TEST_MMPROJ", "mmproj-F16.gguf")
MTP = os.environ.get("AVALON_TEST_MTP", "MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf")
BIN = os.environ.get("AVALON_TEST_BIN", "llama-server")
FULL_KV_MIB = int(os.environ.get("AVALON_TEST_FULL_KV_MIB", "3454"))
DECODE400_CAP_S = int(os.environ.get("DECODE400_CAP", "120"))
ALIAS = "qwen3.8-flash-next"

# the suite's conftest sets PORT after this module is imported, so the port
# and the server args are resolved when a cell runs, not at import; the test
# sits 20 above PORT because the suite's preset servers live inside the
# 10-port block that PORT opens
def port() -> int:
    return int(os.environ.get("AVALON_TEST_PORT",
                              str(int(os.environ.get("PORT", "8080")) + 20)))


def url() -> str:
    return f"http://127.0.0.1:{port()}"


# the reported repro config, and the layouts that bracket it
BASE_ARGS = [
    "-m", MODEL, "--mmproj", MMPROJ, "--no-mmproj-offload", "--image-min-tokens", "1024",
    "-c", "262144", "-b", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0", "--jinja",
]


def server_tail(draft: bool):
    tail = ["--alias", ALIAS, "--host", "127.0.0.1", "--port", str(port())]
    if draft:
        tail += ["-md", MTP, "--spec-type", "ngram-simple,draft-mtp", "-ubd", "256",
                 "-ctkd", "q8_0", "-ctvd", "q8_0"]
    return tail


CELLS = {
    # name: (args, gate(kv, pool), what the gate expects)
    "control_gpu_kv": (
        lambda: BASE_ARGS + ["-ub", "32768", "--parallel", "1",
                             "--cache-ram", "12288"] + server_tail(True),
        lambda kv, pool: kv == FULL_KV_MIB and pool and pool > 0,
        f"the full cache on the GPU ({FULL_KV_MIB} MiB) plus a live expert pool"),
    "spill_p1_moeoff": (
        lambda: BASE_ARGS + ["-ub", "32768", "--parallel", "1", "--moe-cache", "off",
                             "-fitt", "4096", "--cache-ram", "12288"] + server_tail(False),
        lambda kv, pool: kv is not None and 0 < kv < FULL_KV_MIB,
        f"partial spill: 0 < kv < {FULL_KV_MIB} MiB"),
    "spill_p2_pool": (
        lambda: BASE_ARGS + ["-ub", "32768", "--parallel", "2", "--kv-unified",
                             "--cache-ram", "12288"] + server_tail(True),
        lambda kv, pool: kv == 0 and pool and pool > 0,
        "kv 0 on the GPU with the expert pool on the device"),
}

# the clean greedy outputs; predicates, not exact strings, so a correct
# answer wrapped by the template still passes
SMALL_PROBES = [
    ("math", "What is 17*23? Reply with just the number.", lambda c: "391" in c),
    ("repeat", "Repeat exactly these words and nothing else: quartz otter marble",
     lambda c: all(w in c for w in ("quartz", "otter", "marble"))),
    ("code", "def f(x):\n    return x + 1\n\nWhat integer does f(41) return? Reply with just the number.",
     lambda c: "42" in c),
]
DECODE400_PROMPT = "List every integer from 1 to 400 in order, space separated, nothing else."

KV_PAT = (r"\[mem\] gpu .*?free (\d+) MiB, kv (\d+) MiB"
          r"(?:, pool (\d+)/(\d+) experts \((\d+) MiB\))?")

PROC = None


def _stop_server():
    if PROC is not None and PROC.poll() is None:
        PROC.terminate()
        try:
            PROC.wait(timeout=30)
        except subprocess.TimeoutExpired:
            PROC.kill()


def _on_signal(signum, frame):
    _stop_server()
    sys.exit(2)


def port_free() -> bool:
    try:
        urllib.request.urlopen(f"{url()}/health", timeout=2)
        return False
    except urllib.error.URLError as e:
        return isinstance(e.reason, ConnectionRefusedError)
    except Exception:
        return False


def health() -> bool:
    try:
        with urllib.request.urlopen(f"{url()}/health", timeout=5) as r:
            return r.read() == b'{"status":"ok"}'
    except Exception:
        return False


def chat(prompt: str, timeout: int) -> dict:
    body = {"model": ALIAS, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 400, "temperature": 0, "seed": 42,
            "reasoning_effort": "none"}
    req = urllib.request.Request(f"{url()}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return {"content": d["choices"][0]["message"].get("content") or ""}
    except Exception as e:
        return {"error": repr(e)}


def stream_decode400(cap: int):
    # the wall-clock cap is enforced by a watchdog that closes the socket:
    # a cap checked only between chunks can be outrun by a stalled stream
    body = {"model": ALIAS, "messages": [{"role": "user", "content": DECODE400_PROMPT}],
            "max_tokens": 2200, "temperature": 0, "seed": 42,
            "reasoning_effort": "none", "stream": True}
    req = urllib.request.Request(f"{url()}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    content, end = [], "done"
    try:
        r = urllib.request.urlopen(req, timeout=cap)
    except Exception as e:
        return "", f"stall: no response in {cap} s ({e!r})"

    def abort():
        nonlocal end
        end = f"cap {cap} s reached"
        try:
            r.close()
        except Exception:
            pass

    watchdog = threading.Timer(cap, abort)
    watchdog.start()
    try:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            piece = (d.get("choices") or [{}])[0].get("delta", {}).get("content")
            if piece:
                content.append(piece)
            if time.time() - t0 > cap:
                break
    except Exception as e:
        if end == "done":
            end = f"stream error: {e!r}"
    finally:
        watchdog.cancel()
    return "".join(content), end


def mem_state(log_path: str):
    """kv and pool experts from the last [mem] line the server printed."""
    kv = pool = None
    try:
        raw = open(log_path, errors="replace").read().replace("\0", "")
    except FileNotFoundError:
        return None, None
    for ln in raw.splitlines():
        m = re.search(KV_PAT, ln)
        if m:
            kv = int(m.group(2))
            pool = int(m.group(4)) if m.group(4) else None
    return kv, pool


def run_cell(name: str, log_path: str) -> dict:
    global PROC
    argfn, gate, why = CELLS[name]
    args = argfn()
    probes = []
    log = open(log_path, "w")
    try:
        try:
            PROC = subprocess.Popen([BIN] + args, cwd=MODEL_DIR, stdout=log, stderr=log)
        except OSError as e:
            return {"cell": name, "verdict": "SETUP", "reason": f"server launch failed: {e!r}"}
        t0 = time.time()
        while time.time() - t0 < 600 and not health():
            if PROC.poll() is not None:
                return {"cell": name, "verdict": "SETUP", "reason": "server died at startup"}
            time.sleep(3)
        for pname, prompt, check in SMALL_PROBES:
            r = chat(prompt, 120)
            content = r.get("content", "")
            err = r.get("error")
            probes.append({"probe": pname,
                           "pass": err is None and check(content),
                           "content": content[:120], **({"error": err} if err else {})})
        content, end = stream_decode400(DECODE400_CAP_S)
        probes.append({"probe": "decode400", "end": end,
                       "pass": end == "done" and "399 400" in content,
                       "content": content[:120]})
    finally:
        _stop_server()
        log.close()
    kv, pool = mem_state(log_path)
    if not gate(kv, pool):
        return {"cell": name, "verdict": "INCONCLUSIVE", "probes": probes, "kv": kv, "pool": pool,
                "reason": f"regime gate not met (kv={kv} MiB, pool={pool}): expected {why}"}
    fails = [p for p in probes if p.get("pass") is False]
    if fails:
        notes = "; ".join("%s -> %r" % (p["probe"], (p.get("content") or
                         p.get("error", p.get("end", "")))[:70]) for p in fails)
        return {"cell": name, "verdict": "FAIL", "probes": probes, "kv": kv, "pool": pool,
                "reason": notes}
    return {"cell": name, "verdict": "PASS", "probes": probes, "kv": kv, "pool": pool, "reason": ""}


def run_all(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    if not port_free():
        print(f"port {port()} busy - the test boots its own server")
        return 2
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rc = 0
    for name in CELLS:
        print(f"== {name} ==", flush=True)
        res = run_cell(name, os.path.join(out_dir, f"kv_host_junk_{name}_{ts}_server.log"))
        print(f"VERDICT {res['cell']}: {res['verdict']}"
              + (f" - {res['reason']}" if res["reason"] else ""), flush=True)
        with open(os.path.join(out_dir, f"kv_host_junk_{name}_{ts}.json"), "w") as f:
            json.dump(res, f, indent=1)
        code = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3, "SETUP": 2}[res["verdict"]]
        if code == 2:
            return 2
        # a FAIL outranks an inconclusive cell: one gate miss must not hide
        # a corruption seen in another cell
        if code == 1:
            rc = 1
        elif code == 3 and rc == 0:
            rc = 3
    return rc


# pytest integration: needs the big model and RAM class, so CI skips; on a
# machine that has them, FAIL is a real regression, INCONCLUSIVE is not a
# verdict; runs are slow (~15 min of cold servers), so tests.sh excludes
# this by default and SLOW_TESTS=1 includes it
def _skip_if_unavailable():
    if not MODEL_DIR or not os.path.isdir(MODEL_DIR):
        pytest.skip("AVALON_TEST_MODEL_DIR not set or not a directory")
    for f in (MODEL, MMPROJ, MTP):
        if not os.path.exists(os.path.join(MODEL_DIR, f)):
            pytest.skip(f"{f} not found under AVALON_TEST_MODEL_DIR")


def test_kv_host_junk(tmp_path):
    _skip_if_unavailable()
    rc = run_all(str(tmp_path))
    if rc == 1:
        pytest.fail("greedy output changed with KV placement (see the cell verdicts above)")
    if rc == 2:
        pytest.fail("server setup failed")
    if rc == 3:
        pytest.skip("no cell entered its regime")


if pytest is not None:
    test_kv_host_junk = pytest.mark.slow(test_kv_host_junk)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    out = os.environ.get("AVALON_TEST_OUTDIR") or tempfile.mkdtemp(prefix="kv_host_junk-")
    print(f"artifacts: {out}")
    sys.exit(run_all(out))
