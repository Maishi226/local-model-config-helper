"""Find the 4-bit MLX version of every model in our list, for mlx-lm.

Asks Hugging Face's public API which 4-bit versions mlx-community (and lmstudio-community) has of each model, and reads
their size, model type and original model. It only reads information: no model is downloaded. The result is a list of
candidates; which one the website uses is decided afterwards.

Run on your own computer, from the project folder:  python3 tools/find_mlx_models.py
Writes mlx_candidates.json in the project folder. Needs Python 3.9+ and curl; about 5 to 10 minutes.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
API = "https://huggingface.co/api/models"
AUTHORS = ("mlx-community", "lmstudio-community")
FOUR_BIT = re.compile(r"4[-_]?bit", re.I)
MAX_DETAILS = 6                          # candidates per model whose files are looked up


def get(url):
    """The JSON answer, or None when Hugging Face has nothing there. Stops the script when there is no connection."""
    for attempt in range(8):
        time.sleep(0.4)
        out = subprocess.run(["curl", "-gsSL", "-m", "40", "-w", "\n%{http_code}", url], capture_output=True, text=True)
        body, _, code = out.stdout.rpartition("\n")
        if code == "200":
            try:
                return json.loads(body)
            except ValueError:
                pass
        elif code in ("400", "401", "403", "404"):
            return None
        wait = 60 if code == "429" else 5 * (attempt + 1)
        print(f"    (HTTP {code or '000'}: waiting {wait} s, then trying again)", flush=True)
        time.sleep(wait)
    sys.exit("Hugging Face does not answer. Check the internet connection and run this again later.")


def candidates(hf_name):
    short = hf_name.split("/")[-1]
    found = {}
    for author in AUTHORS:
        for query in (f"filter=base_model:quantized:{quote(hf_name)}", f"search={quote(short)}"):
            for m in get(f"{API}?author={author}&{query}&limit=100") or []:
                if FOUR_BIT.search(m["id"]):
                    found[m["id"]] = m.get("downloads") or 0
    # Shortest names first: additions such as "-abliterated" or "-OptiQ" mean it is not the plain version.
    names = sorted(found, key=lambda i: (len(i.split("/")[1]), -found[i]))
    return names[:MAX_DETAILS], len(names)


def details(repo):
    info = get(f"{API}/{repo}?blobs=true")
    if info is None:
        return None
    config = info.get("config") or {}
    files = info.get("siblings") or []
    return {
        "repo": info.get("id", repo),
        "gb": round(sum(s.get("size") or 0 for s in files if s["rfilename"].endswith(".safetensors")) / 1e9, 3),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "quantization": config.get("quantization_config"),
        "base_model": [t[len("base_model:"):] for t in info.get("tags") or [] if t.startswith("base_model:")],
        "library": info.get("library_name"),
        "pipeline": info.get("pipeline_tag"),
        "chat_template": any("chat_template" in s["rfilename"] for s in files)
                         or "chat_template" in (config.get("tokenizer_config") or {}),
        "gated": info.get("gated"),
        "downloads": info.get("downloads"),
        "last_modified": info.get("lastModified"),
    }


def main():
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    names = list(dict.fromkeys(m.get("hf_name") or m["name"] for m in models))
    result, missing = {}, 0
    for i, hf_name in enumerate(names, 1):
        repos, total = candidates(hf_name)
        result[hf_name] = [d for d in map(details, repos) if d]
        missing += not result[hf_name]
        first = result[hf_name][0] if result[hf_name] else None
        print(f"[{i:3}/{len(names)}] {hf_name:48} " +
              (f"{total} found, e.g. {first['repo']} ({first['gb']} GB)" if first else "none"), flush=True)
    (ROOT / "mlx_candidates.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal: {len(names)} models, {len(names) - missing} with a 4-bit MLX version, {missing} without")
    print("Saved: mlx_candidates.json")


if __name__ == "__main__":
    main()
