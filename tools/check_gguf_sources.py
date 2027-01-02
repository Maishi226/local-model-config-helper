"""Check the Hugging Face GGUF downloads that the "Set the context length" page gives for LM Studio and llama.cpp.

For every model that the "Set the context length" page gives a repository name for, this asks Hugging Face whether the repository exists, whether
it can be downloaded without an account, and which GGUF files it holds. It compares the version the "Set the context length" page
names (gguf_pick in data/models.json, otherwise Q4_K_M) with the size our memory formula uses. It only reads file lists: no model is
downloaded.

Run on your own computer, from the project folder:  python3 tools/check_gguf_sources.py
Writes gguf_check.csv in the project folder (not committed to git). Needs Python 3.9+ and curl; about 2 minutes.
"""
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRONG_GGUF = {"command-r", "phi3"}      # keep the same as WRONG_GGUF in docs/app.js
TOLERANCE = 0.10                        # a default file more than 10% larger may not fit where the website says it does


def repos_of(model):
    """The repository the "Set the context length" page gives first, then the others in our list (same rule as ggufRepo in docs/app.js)."""
    if model["ollama_name"] in WRONG_GGUF:
        return []
    repos = list(model.get("gguf_sources") or [])
    pick = model.get("gguf_pick")
    return [pick["repo"]] + [r for r in repos if r != pick["repo"]] if pick else repos


def fetch(repo):
    """(HTTP status, answer) from Hugging Face's public API. Status 0: no connection."""
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    status, body = 0, ""
    for attempt in range(4):
        out = subprocess.run(["curl", "-sSL", "-m", "30", "-w", "\n%{http_code}", url], capture_output=True, text=True)
        body, _, code = out.stdout.rpartition("\n")
        status = int(code) if code.isdigit() else 0
        if status not in (0, 429) and status < 500:
            break
        time.sleep(5 * (attempt + 1))
    try:
        return status, json.loads(body) if status == 200 else None
    except ValueError:
        return 0, None


def gguf_files(info):
    """{file name: GB}, with split files added up, without vision parts (mmproj) and helper files."""
    files = {}
    for s in info.get("siblings") or []:
        name = s["rfilename"]
        if not name.lower().endswith(".gguf") or re.search(r"mmproj|imatrix|draft|eagle|dflash|(^|/)mtp", name, re.I):
            continue
        whole = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", name, flags=re.I)
        files[whole] = files.get(whole, 0) + (s.get("size") or 0) / 1e9
    return files


def params_of(text):
    m = re.fullmatch(r"([\d.]+)([BM])", text or "")
    return float(m[1]) * (1e9 if m[2] == "B" else 1e6) if m else None


def judge(model, repo, info):
    """Compare one repository with our data."""
    want = model["ctx"]["weights_gib"] * 1.073741824            # GiB -> GB, without the vision part
    files = gguf_files(info)
    vision = [(s.get("size") or 0) / 1e9 for s in info.get("siblings") or []
              if re.search(r"mmproj.*(?<!B)F16\.gguf$", s["rfilename"], re.I)]
    if vision and not model["ctx"].get("projector_gib"):        # Ollama's single file already holds the vision part
        files = {f: size + vision[0] for f, size in files.items()}
    r = {"repo": repo, "expected_gb": round(want, 2)}
    if info.get("gated"):
        return dict(r, result="LOGIN", note="needs a Hugging Face account")
    if not files:
        return dict(r, result="NO_GGUF", note="the repository has no GGUF model file")
    quant = (model.get("gguf_pick") or {}).get("quant", "Q4_K_M")
    default = next((f for f in files if re.search(rf"(^|[-._/]){re.escape(quant)}\.gguf$", f, re.I)), None)
    if default is None:
        return dict(r, result="NO_VERSION", note=f"there is no {quant} version")
    closest = min(files, key=lambda f: abs(files[f] - want))
    gguf = info.get("gguf") or {}
    r.update(default_file=default, default_gb=round(files[default], 2), closest_file=closest,
             closest_gb=round(files[closest], 2), architecture=gguf.get("architecture", ""))
    notes, result = [], "OK"
    ours, theirs = params_of(model.get("parameter_count")), gguf.get("total")
    if files[default] > want * (1 + TOLERANCE):
        result = "LARGER"
        notes.append("the file is larger than we calculate with")
    elif files[default] < want * (1 - TOLERANCE):
        result = "SMALLER"
        notes.append("the file is smaller: it fits, but is more compressed than Ollama's")
    if abs(files[closest] - want) > want * TOLERANCE:
        notes.append("no file is within 10% of our size")
    if ours and theirs and abs(theirs - ours) > ours * 0.25:      # ours may include the vision part
        result = "OTHER_MODEL?"
        notes.append(f"{theirs / 1e9:.2f}B parameters there, {model['parameter_count']} in our list")
    return dict(r, result=result, note="; ".join(notes))


def main():
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    todo = [m for m in models if m["ctx"]["runner"] != "mlx" and repos_of(m)]
    cache, rows = {}, []

    def check(model, repo):
        if repo not in cache:
            cache[repo] = fetch(repo)
            time.sleep(0.3)
        status, info = cache[repo]
        if status == 200 and info is not None:
            return judge(model, repo, info)
        if status == 0 or status == 429 or status >= 500:
            return {"repo": repo, "result": "NO_ANSWER", "note": f"no usable answer (HTTP {status}); run again"}
        return {"repo": repo, "result": "MISSING", "note": f"does not exist or is private (HTTP {status})"}

    for i, model in enumerate(todo, 1):
        first, *others = repos_of(model)
        row = check(model, first)
        if row["result"] == "NO_ANSWER" and i == 1:
            sys.exit("Cannot reach huggingface.co. Check the internet connection and run this again.")
        if row["result"] not in ("OK", "SMALLER", "NO_ANSWER"):
            better = next((r for r in others if check(model, r)["result"] == "OK"), None)
            row["use_instead"] = better or ""
        row = {"model": model["ollama_name"], **row}
        rows.append(row)
        print(f"[{i:3}/{len(todo)}] {row['result']:13} {row['model']:30} {row['repo']}"
              + (f"  ({row['note']})" if row["note"] else "")
              + (f"  -> {row['use_instead']}" if row.get("use_instead") else ""), flush=True)

    fields = ["model", "result", "repo", "use_instead", "expected_gb", "default_file", "default_gb", "closest_file",
              "closest_gb", "architecture", "note"]
    with open(ROOT / "gguf_check.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    print("\nTotal:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])))
    print("Saved: gguf_check.csv")


if __name__ == "__main__":
    main()
