"""The study's results table from evaluation runs on disk.

Layout: runs/eval/<model label>/<benchmark>/s<seed>/part-*.parquet (one `rua eval` per cell).
The table reports success per benchmark with a 95% interval clustered over seeds and tasks, and
the PRO drop (Spatial minus PRO-Spatial), the headline of part 2.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..episodes import read_metas
from .stats import clustered_bootstrap_ci, markdown_table

BENCH_ORDER = ("libero_spatial", "libero_pro_spatial", "libero_plus_spatial")


def collect(root: str | Path) -> dict[str, dict[str, list[dict]]]:
    """{model: {benchmark: [episode meta, ...]}}"""
    out: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    root = Path(root)
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for bench_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            if not any(bench_dir.rglob("*.parquet")):
                continue
            out[model_dir.name][bench_dir.name].extend(read_metas(bench_dir))
    return out


def results_table(root: str | Path) -> str:
    data = collect(root)
    rows = []
    for model, benches in data.items():
        row: dict = {"model": model}
        for bench in BENCH_ORDER:
            metas = benches.get(bench, [])
            if not metas:
                continue
            clusters: dict[str, list[float]] = defaultdict(list)
            for m in metas:
                spec = m.get("spec", {})
                clusters[f"{spec.get('seed')}/{spec.get('suite')}/{spec.get('task')}"].append(float(bool(m.get("success"))))
            rate = sum(sum(v) for v in clusters.values()) / sum(len(v) for v in clusters.values())
            lo, hi = clustered_bootstrap_ci(clusters)
            row[bench] = f"{100 * rate:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] (n={len(metas)})"
            row[f"_{bench}"] = rate
        if "_libero_spatial" in row and "_libero_pro_spatial" in row:
            row["pro_drop_pp"] = f"{100 * (row['_libero_spatial'] - row['_libero_pro_spatial']):.1f}"
        rows.append(row)
    columns = ["model", *[b for b in BENCH_ORDER if any(b in r for r in rows)], "pro_drop_pp"]
    return markdown_table([{c: r.get(c) for c in columns} for r in rows], columns)
