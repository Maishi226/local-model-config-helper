"""Our model ranking for mlx-lm: every Mac, with the 4-bit MLX version the website gives for each model.

    python3 rank_mlxlm.py          (run in ctx_tool/model_rank, after rank.py)

Writes output/rankings_mlxlm.json. Same score as rank.py (quality x speed factor). Differences:
  - the models are those with "mlx_pick" in ../data/models.json (found with tools/find_mlx_models.py), with the size of that file;
  - a model fits when the file + 0.5 GB fits, as for Ollama's MLX builds: MLX memory is not predicted;
  - the quality score is that of the GGUF build of the same model (usually also about 4-bit), from output/rankings.json.
None of these files was tested with mlx-lm by us.
"""
from __future__ import annotations

import datetime
import json
import sys

import common
from speed import read_bytes, speed_factor, tok_per_s


def mlx_entry(m: dict) -> dict:
    """The model as mlx-lm uses it. Same rule as mlxEntry() in docs/app.js."""
    gb = m["mlx_pick"]["gb"]
    return {**m, "download_gb": gb, "ctx": {**m["ctx"], "runner": "mlx", "weights_gib": gb * 1e9 / 1024 ** 3, "projector_gib": 0}}


def build() -> dict:
    ctx = common.ctx_tool_dir(None)
    sys.path.insert(0, str(ctx))
    import ctx_planner

    base = json.loads((common.OUTPUT / "rankings.json").read_text(encoding="utf-8"))
    if base["inputs"]["ctx_tool_models_json_sha256"] != common.models_sha256(ctx / "data" / "models.json"):
        sys.exit("data/models.json changed since output/rankings.json was made: run rank.py first")
    quality, efficiency = base["quality"], base["speed"]["efficiency"]
    models = [mlx_entry(m) for m in common.load_models(ctx) if m.get("mlx_pick")]
    by_name = {m["ollama_name"]: m for m in models}
    profiles, unranked = {}, {}
    for cfg in common.load_macs(ctx):
        rows, skipped = [], []
        for name, _ in ctx_planner.fit_list(models, cfg["gpu_usable_gb"], {}):
            q = quality[name]
            tps = tok_per_s(read_bytes(by_name[name], q["active_params_b"], q["params_b"]), "mlx", cfg.get("bandwidth_gbps"), efficiency)
            if q["evidence"] == "none":
                skipped.append({"model": name, "reason": "no benchmark data"})
                continue
            sf = speed_factor(tps)
            rows.append({"model": name, "score": round(q["quality"] * sf, 1), "quality": q["quality"],
                         "est_tok_per_s": None if tps is None else round(tps, 1), "speed_factor": round(sf, 3)})
        rows.sort(key=lambda r: (-r["score"], -r["quality"], r["model"]))
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        profiles[cfg["profile"]] = rows
        unranked[cfg["profile"]] = sorted(skipped, key=lambda r: r["model"])
    return {"about": "Our own model ranking for mlx-lm on Macs (model_rank/rank_mlxlm.py).",
            "created": datetime.date.today().isoformat(),
            "not_tested": "The quality is that of the GGUF build; none of the MLX files was tested with mlx-lm.",
            "inputs": {"quality_from": f"output/rankings.json, created {base['created']}"},
            "profiles": profiles, "unranked": unranked}


if __name__ == "__main__":
    out = build()
    (common.OUTPUT / "rankings_mlxlm.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote rankings_mlxlm.json: {len(out['profiles'])} Macs, {sum(map(len, out['profiles'].values()))} ranked rows")
