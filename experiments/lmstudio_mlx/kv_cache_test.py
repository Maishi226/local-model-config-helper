"""Does a q8_0 or q4_0 KV cache save the memory our formula says, in LM Studio (GGUF)?

Run on the Mac, after lmstudio_test.py:   python3 experiments/lmstudio_mlx/kv_cache_test.py
Loads Llama 3.2 3B (GGUF) with a context length of 16,384 and an f16, q8_0 and q4_0 KV cache, records the memory of LM Studio's
processes, and asks for the three codes hidden in a text of about 3,200 tokens. LM Studio's REST interface cannot set the
KV cache type, so loading goes through its Python package, which is installed into a temporary folder and removed again.
Nothing is changed in LM Studio's own settings. Results: kv_cache_test.json next to this file.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import lmstudio_test as base  # noqa: E402

LENGTH = 16384
KIB_PER_TOKEN = 112                                      # Llama 3.2 3B, f16 (data/models.json)
BYTES = {"f16": 2, "q8_0": 1.0625, "q4_0": 0.5625}       # per value, llama.cpp's storage formats


def formula_gib(kv):
    return LENGTH * KIB_PER_TOKEN * BYTES[kv] / 2 / 1024 ** 2


def with_package():
    """Run this file again with a temporary Python that has LM Studio's package."""
    with tempfile.TemporaryDirectory() as tmp:
        print("Installing LM Studio's Python package into a temporary folder...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", tmp], check=True)
        python = str(Path(tmp) / "bin" / "python")
        subprocess.run([python, "-m", "pip", "-q", "install", "--disable-pip-version-check", "lmstudio>=1.5.0"], check=True)
        return subprocess.run([python, __file__, "--inside"]).returncode


def run(client, key, kv):
    base.unload_all()
    r = {"kv_cache": kv, "context_length": LENGTH, "memory_before_gib": base.memory_gib(), "formula_kv_gib": round(formula_gib(kv), 3)}
    config = {"contextLength": LENGTH, "flashAttention": True, "llamaKCacheQuantizationType": kv, "llamaVCacheQuantizationType": kv,
              "gpu": {"ratio": 1.0}}
    name = f"kv-test-{kv}"
    try:
        model = client.llm.load_new_instance(key, name, config=config)
        cfg = model.get_load_config()
        r["load_config"] = {k: str(v) for k, v in (cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)).items() if "template" not in k.lower()}
    except Exception as e:                               # the message is what we need to see
        return {**r, "result": "could not load", "error": str(e)[:500]}
    time.sleep(4)
    r["memory_loaded_gib"] = base.memory_gib()
    status, a = base.call("POST", "/v1/chat/completions", {"model": name, "temperature": 0, "max_tokens": 200,
                          "messages": [{"role": "user", "content": base.question()}]}, 600)
    r["memory_after_gib"] = base.memory_gib()
    if status != 200 or not isinstance(a, dict) or a.get("error"):
        return {**r, "result": "error", "error": a}
    answer = a["choices"][0]["message"].get("content") or ""
    return {**r, "result": f"{sum(c in answer for c in base.CODES)} of 3 codes", "answer": answer[-300:], "usage": a.get("usage")}


def main():
    import lmstudio
    started, rows = base.start_server(), []
    try:
        spec = next(m for m in base.MODELS if m["format"] == "gguf")
        m = base.find(spec) or base.download(spec)
        if not m:
            sys.exit("Llama 3.2 3B (GGUF) was not found in LM Studio.")
        with lmstudio.Client("localhost:1234") as client:
            for kv in BYTES:
                r = run(client, m.get("key") or m.get("id"), kv)
                rows.append(r)
                print(f"  {kv:5} {r['result']:15} memory {r['memory_before_gib']} -> {r.get('memory_loaded_gib')} GiB loaded", flush=True)
                if "error" in r:
                    print("    " + str(r["error"])[:300])
                (HERE / "kv_cache_test.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "model": m.get("key"),
                    "package": lmstudio.__version__ if hasattr(lmstudio, "__version__") else None, "runs": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
        base.unload_all()
    finally:
        if started:
            subprocess.run([str(base.LMS), "server", "stop"], capture_output=True)
    first = rows[0].get("memory_loaded_gib")
    for r in rows[1:]:
        if first and r.get("memory_loaded_gib"):
            print(f"{r['kv_cache']}: {first - r['memory_loaded_gib']:.2f} GiB less than f16 (formula: {formula_gib('f16') - r['formula_kv_gib']:.2f})")
    print("Saved: kv_cache_test.json")


if __name__ == "__main__":
    if "--inside" in sys.argv:
        main()
    else:
        sys.exit(with_package())
