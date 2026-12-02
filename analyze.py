"""Statistical analysis & auto-table generator (single source of truth).

Reads results/runs_<mode>.json and outputs:
  - results/summary.tsv           (machine-readable summary of all configs)
  - results/table_main.tex        (LaTeX main results table)
  - results/table_tests.tex       (LaTeX statistical comparison vs baseline)
  - results/table_main.md         (Markdown table for GitHub README)
"""

import argparse
import json
import os
import numpy as np
from scipy import stats


def iqm(values):
    """Interquartile mean (Agarwal et al., NeurIPS 2021)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    if n < 4:
        return float(np.mean(v))
    k = n // 4
    return float(np.mean(v[k : n - k]))


def ci95(values):
    """Mean and 95% Student-t confidence interval over seeds."""
    v = np.asarray(values, dtype=np.float64)
    m = float(np.mean(v))
    if len(v) < 2 or np.std(v, ddof=1) == 0:
        return m, m, m
    se = float(stats.sem(v))
    h = se * float(stats.t.ppf(0.975, len(v) - 1))
    return m, m - h, m + h


def cohens_d(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def episodes_to_threshold(probe_eps, probe_scores, threshold):
    for ep, sc in zip(probe_eps, probe_scores):
        if sc >= threshold:
            return int(ep)
    return None


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def analyze(json_path, out_dir="results"):
    with open(json_path) as f:
        data = json.load(f)

    runs = data["runs"]
    configs = data["configs"]
    has_endurance = all(r.get("endurance") is not None for r in runs)

    rows = []
    by_id = {}
    for cfg in configs:
        rs = [r for r in runs if r["id"] == cfg["id"]]
        pipes = [r["eval"]["mean_pipes"] for r in rs]
        steps = [r["eval"]["mean_steps"] for r in rs]
        caps = [r["eval"]["cap_rate"] for r in rs]
        margins = [r["eval"]["mean_clearance_px"] for r in rs if r["eval"]["mean_clearance_px"] > 0]
        entries = [r["nonzero_entries"] for r in rs]
        ep10 = [episodes_to_threshold(r["probe_eps"], r["probe_scores"], 10.0) for r in rs]
        ep10_valid = [e for e in ep10 if e is not None]

        m, lo, hi = ci95(pipes)
        row = {
            "id": cfg["id"],
            "label": cfg["label"],
            "act": cfg["act"],
            "n_seeds": len(rs),
            "pipes_mean": m,
            "pipes_lo": lo,
            "pipes_hi": hi,
            "pipes_iqm": iqm(pipes),
            "per_seed": pipes,
            "steps_mean": float(np.mean(steps)),
            "cap_pct": 100.0 * float(np.mean(caps)),
            "margin_px": float(np.mean(margins)) if margins else 0.0,
            "entries_k": float(np.mean(entries)) / 1000.0,
            "med_ep10": int(np.median(ep10_valid)) if len(ep10_valid) >= len(rs) / 2 else None,
        }
        if has_endurance:
            epipes = [r["endurance"]["mean_pipes"] for r in rs]
            em, elo, ehi = ci95(epipes)
            row.update({"endur_mean": em, "endur_lo": elo, "endur_hi": ehi, "endur_iqm": iqm(epipes)})
        rows.append(row)
        by_id[cfg["id"]] = row

    os.makedirs(out_dir, exist_ok=True)

    # 1. Machine-readable TSV
    tsv_path = os.path.join(out_dir, "summary.tsv")
    cols = ["id", "label", "act", "n_seeds", "pipes_mean", "pipes_lo", "pipes_hi", "pipes_iqm",
            "steps_mean", "cap_pct", "margin_px", "entries_k", "med_ep10"]
    if has_endurance:
        cols += ["endur_mean", "endur_lo", "endur_hi", "endur_iqm"]
    with open(tsv_path, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            vals = [f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c] if r[c] is not None else "-") for c in cols]
            f.write("\t".join(vals) + "\n")

    # 2. Statistical tests vs baseline (tab_sparse_3d)
    base = by_id["tab_sparse_3d"]["per_seed"]
    tests = []
    for r in rows:
        if r["id"] == "tab_sparse_3d":
            continue
        a = r["per_seed"]
        diff = float(np.mean(a) - np.mean(base))
        _, pw = stats.ttest_ind(a, base, equal_var=False)
        _, pm = stats.mannwhitneyu(a, base, alternative="two-sided")
        d = cohens_d(a, base)
        tests.append({"id": r["id"], "label": r["label"], "diff": diff, "d": d, "pw": float(pw), "pm": float(pm)})

    # 3. Markdown table (for README)
    md_lines = [
        "| Act | Configuration | Pipes (Cap 59) [95% CI] | IQM | Cap Hits | Endurance (Cap 299) | Wall Margin | Ep to 10 | Params |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        ep10_s = f"{r['med_ep10']:,}" if r["med_ep10"] is not None else "—"
        end_s = f"**{r['endur_mean']:.1f}**" if has_endurance else "—"
        md_lines.append(
            f"| Act {r['act']} | {r['label']} | **{r['pipes_mean']:.2f}** [{r['pipes_lo']:.1f}, {r['pipes_hi']:.1f}] "
            f"| {r['pipes_iqm']:.1f} | {r['cap_pct']:.0f}% | {end_s} | {r['margin_px']:.1f} px | {ep10_s} | {r['entries_k']:.1f}k |"
        )
    b = data["baselines"]
    h_end = f"{b['heuristic_endurance']['mean_pipes']:.1f}" if b.get("heuristic_endurance") else "—"
    md_lines.append(
        f"| Ref | Hand-Coded Heuristic | {b['heuristic']['mean_pipes']:.2f} | — | {100*b['heuristic']['cap_rate']:.0f}% "
        f"| {h_end} | {b['heuristic']['mean_clearance_px']:.1f} px | — | 0 |"
    )
    with open(os.path.join(out_dir, "table_main.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 4. LaTeX tables
    tex_main = [
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"Configuration & Pipes [95\% CI] & IQM & Cap & Endurance & Margin & Ep$\ge$10 \\\midrule",
    ]
    for r in rows:
        lbl = r["label"].replace("λ", r"$\lambda$")
        ep10_s = f"{r['med_ep10']:,}" if r["med_ep10"] is not None else "--"
        end_s = f"{r['endur_mean']:.1f}" if has_endurance else "--"
        tex_main.append(
            f"{lbl} & {r['pipes_mean']:.2f} [{r['pipes_lo']:.1f}, {r['pipes_hi']:.1f}] "
            f"& {r['pipes_iqm']:.1f} & {r['cap_pct']:.0f}\\% & {end_s} & {r['margin_px']:.1f}px & {ep10_s} \\\\"
        )
    tex_main.append(r"\bottomrule\end{tabular}")
    with open(os.path.join(out_dir, "table_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_main) + "\n")

    tex_tests = [
        r"\begin{tabular}{@{}lcccc@{}}\toprule",
        r"Configuration vs.\ Baseline & $\Delta$ Pipes & Cohen's $d$ & Welch $p$ & Mann--Whitney $p$ \\\midrule",
    ]
    for t in tests:
        lbl = t["label"].replace("λ", r"$\lambda$")
        tex_tests.append(f"{lbl} & {t['diff']:+.2f} & {t['d']:+.2f} & {fmt_p(t['pw'])} & {fmt_p(t['pm'])} \\\\")
    tex_tests.append(r"\bottomrule\end{tabular}")
    with open(os.path.join(out_dir, "table_tests.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_tests) + "\n")

    print("\n".join(md_lines))
    print("\nStatistical comparisons vs Tabular Q (Sparse, 3D):")
    for t in tests:
        print(f"  {t['label']:32s}  diff={t['diff']:+6.2f}  d={t['d']:+6.2f}  Welch p={fmt_p(t['pw'])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/runs_full.json")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    analyze(args.input, args.out)
