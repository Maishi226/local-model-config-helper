"""Does LM Studio's context length setting matter for MLX models? And does our memory formula hold for its GGUF models?

Run on the Mac, with LM Studio installed and opened at least once:   python3 experiments/lmstudio_mlx/lmstudio_test.py
Everything goes through LM Studio's own local server (http://localhost:1234). For each model it
  1. downloads it if it is not there yet (by its Hugging Face address),
  2. loads it with different context lengths and records the memory before, after loading and after the question,
  3. sends a text of about 3,600 tokens with a code at the start, in the middle and at the end, and asks for all three.
Models: Qwen3.5 4B (MLX, 3 GB) and Llama 3.2 3B (GGUF, 2 GB). Add --big for Gemma 4 12B (MLX, 6.7 GB).
Models that are loaded in LM Studio when it starts are unloaded. Results: lmstudio_test.json next to this file.
"""
import json
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://localhost:1234"
LMS = Path.home() / ".lmstudio" / "bin" / "lms"
OUT = Path(__file__).resolve().with_name("lmstudio_test.json")
CODES = ["7391", "4826", "1057"]
MODELS = [
    {"name": "Qwen3.5 4B (MLX)", "match": "qwen3.5-4b", "format": "mlx", "lengths": [2048, 8192, 32768],
     "urls": ["https://huggingface.co/mlx-community/Qwen3.5-4B-4bit", "https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit"]},
    {"name": "Llama 3.2 3B (GGUF)", "match": "llama-3.2-3b-instruct", "format": "gguf", "lengths": [2048, 4096, 16384],
     "urls": ["https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF"], "quantization": "Q4_K_M"},
]
BIG = {"name": "Gemma 4 12B (MLX)", "match": "gemma-4-12b-it", "format": "mlx", "lengths": [2048, 8192, 16384],
       "urls": ["https://huggingface.co/mlx-community/gemma-4-12B-it-4bit"]}


def call(method, path, body=None, timeout=60):
    """(HTTP status, answer). Status 0: LM Studio's server does not answer."""
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode(errors="replace")


def start_server():
    """True when this script started the server itself."""
    if call("GET", "/api/v1/models")[0]:
        return False
    if not LMS.exists():
        sys.exit("LM Studio was not found. Install it, open it once, then run this again.")
    print("Starting LM Studio's local server...", flush=True)
    subprocess.run([str(LMS), "server", "start"], capture_output=True, text=True)
    for _ in range(30):
        if call("GET", "/api/v1/models")[0]:
            return True
        time.sleep(1)
    sys.exit("LM Studio's server did not start. Open LM Studio, then run this again.")


def models():
    status, d = call("GET", "/api/v1/models")
    if status != 200:
        sys.exit(f"LM Studio's server answered {status}: {d}\n(If it asks for a token, turn off authentication in its server settings.)")
    return d.get("models") or d.get("data") or []


def find(spec):
    norm = lambda s: re.sub(r"[^a-z0-9.]+", "-", str(s).lower())
    for m in models():
        kind = str(m.get("format") or m.get("compatibility_type") or m.get("selected_variant") or "").lower()
        if spec["match"] in norm(m.get("key") or m.get("id")) and (spec["format"] in kind or not kind):
            return m
    return None


def unload_all():
    for m in models():
        for inst in m.get("loaded_instances") or []:
            call("POST", "/api/v1/models/unload", {"instance_id": inst.get("id") or inst.get("instance_id")})
    time.sleep(4)


def download(spec):
    for url in spec["urls"]:
        body = {"model": url, **({"quantization": spec["quantization"]} if "quantization" in spec else {})}
        status, d = call("POST", "/api/v1/models/download", body, 120)
        if status != 200 or not isinstance(d, dict) or d.get("status") == "failed":
            print(f"  could not download {url}: {status} {d}", flush=True)
            continue
        job = d.get("job_id")
        while job and d.get("status") not in ("completed", "already_downloaded", "failed"):
            time.sleep(3)
            s, new = call("GET", f"/api/v1/models/download/status/{job}")
            d = new if s == 200 else d
            done, total = d.get("downloaded_bytes") or 0, d.get("total_size_bytes") or 0
            print(f"\r  downloading: {done / 1e9:.2f} of {total / 1e9:.2f} GB   ", end="", flush=True)
        print()
        if d.get("status") in ("completed", "already_downloaded"):
            time.sleep(3)
            return find(spec)
    return None


def memory_gib():
    """Memory of all LM Studio processes together (the "Memory" column of Activity Monitor)."""
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    pids = {l.split(None, 1)[0] for l in ps.splitlines() if re.search(r"LM Studio|\.lmstudio|llmster", l) and "lmstudio_test" not in l}
    top = subprocess.run(["top", "-l", "1", "-stats", "pid,mem"], capture_output=True, text=True).stdout
    total = 0.0
    for line in top.splitlines():
        m = re.match(r"\s*(\d+)\*?\s+([\d.]+)([BKMG])", line)
        if m and m[1] in pids:
            total += float(m[2]) * {"B": 1 / 1024 ** 3, "K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1}[m[3]]
    return round(total, 2)


def question():
    rnd = random.Random(7)
    who = "The baker,A teacher,The librarian,A cyclist,The gardener,An old sailor,The nurse,A student".split(",")
    did = "walked to the market,repaired a wooden chair,wrote a long letter,watched the rain,counted the boats,planted a small tree".split(",")
    when = "before breakfast,late in the afternoon,after the storm,on a quiet Sunday,just before sunset,early in the spring".split(",")
    end = "and then went home,and told nobody about it,because the day was warm,and stopped for a cup of tea".split(",")
    para = lambda: " ".join(f"{rnd.choice(who)} {rnd.choice(did)} {rnd.choice(when)} {rnd.choice(end)}." for _ in range(10))
    body = [para() for _ in range(20)]
    return "\n\n".join(["Read the text below. Three secret codes are hidden in it.", f"The FIRST secret code is {CODES[0]}.", *body[:10],
                        f"The SECOND secret code is {CODES[1]}.", *body[10:], f"The THIRD secret code is {CODES[2]}.",
                        "What are the FIRST, SECOND and THIRD secret codes? If you cannot find one, write \"not found\" for it. Answer in one short line."])


def run(spec, key, length):
    unload_all()
    r = {"model": spec["name"], "key": key, "context_length": length, "memory_before_gib": memory_gib()}
    status, d = call("POST", "/api/v1/models/load", {"model": key, "context_length": length, "echo_load_config": True}, 600)
    if status != 200:
        return {**r, "result": "could not load", "error": d}
    r["load_config"] = d.get("load_config")
    time.sleep(4)
    r["memory_loaded_gib"] = memory_gib()
    start = time.time()
    status, a = call("POST", "/v1/chat/completions", {"model": d.get("instance_id") or key, "temperature": 0, "max_tokens": 2500,
                     "messages": [{"role": "user", "content": question()}]}, 1200)
    r["seconds"], r["memory_after_gib"] = round(time.time() - start, 1), memory_gib()
    if status != 200 or not isinstance(a, dict) or a.get("error"):
        return {**r, "result": "error", "error": a}
    choice = a["choices"][0]
    msg = choice["message"]
    text = msg.get("content") or ""
    answer = text.split("</think>")[-1].strip()
    found = [c in answer for c in CODES]
    return {**r, "result": f"{sum(found)} of 3 codes", "found_start_middle_end": found, "answer": answer[-300:], "usage": a.get("usage"),
            "finish_reason": choice.get("finish_reason"), "thinking_tail": (msg.get("reasoning_content") or "")[-300:]}


def main():
    started, rows, notes = start_server(), [], []
    try:
        for spec in MODELS + ([BIG] if "--big" in sys.argv else []):
            print(f"\n{spec['name']}", flush=True)
            m = find(spec) or download(spec)
            if not m:
                print("  not found and not downloaded: skipped")
                notes.append({"skipped": spec["name"], "listed": [x.get("key") or x.get("id") for x in models()]})
                continue
            key = m.get("key") or m.get("id")
            notes.append({"used": {k: v for k, v in m.items() if k != "loaded_instances"}})
            for length in spec["lengths"]:
                r = run(spec, key, length)
                rows.append(r)
                print(f"  context {length:>6}: {r['result']:15} memory {r.get('memory_before_gib')} -> {r.get('memory_loaded_gib')} loaded"
                      f" -> {r.get('memory_after_gib')} GiB after, input {(r.get('usage') or {}).get('prompt_tokens')} tokens, {r.get('seconds')} s", flush=True)
                if "error" in r:
                    print("    " + str(r["error"])[:250])
                OUT.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "models": notes, "runs": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
        unload_all()
    finally:
        if started:
            subprocess.run([str(LMS), "server", "stop"], capture_output=True)
    print(f"\nDone: {len(rows)} runs. Saved: {OUT.name}")


if __name__ == "__main__":
    main()
