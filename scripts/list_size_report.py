"""List-size experiment: how LLM hosts' explicit distributions degrade as the word list grows.

    python scripts/list_size_report.py

Merges the optimal/explicit rows for n = 25, 75, 100 (results/llm_listsize/llm_scores.csv) with the
n = 50 random-list rows (main/n50_s0..s2) from results/llm/llm_scores.csv. For each model and n,
averaged over the 3 seeds (min and max across seeds also reported):
    score, gain = V_LLM - V_unif, ref_gain = V* - V_unif, tv to p*, support / n
and, from the raw jsonl replies:
    uniform_frac  share of parsed replies that are exactly uniform
                  (every list word present and max p / min p < 1.01)
    parse_ok_rate share of answered calls whose reply parsed to a valid distribution
    length_frac   share of answered calls with finish_reason == "length" (truncated)

Writes results/llm_listsize/list_size_summary.csv, score_vs_n.png and gain_vs_n.png.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NEW = ROOT / "results" / "llm_listsize"
OLD = ROOT / "results" / "llm"
N50_LISTS = {"main/n50_s0", "main/n50_s1", "main/n50_s2"}
LABELS = {"anthropic/claude-fable-5.2": "Claude Fable 5.2",
          "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
          "openai/gpt-5.4-mini": "GPT-5.4 Mini"}
COLORS = {"anthropic/claude-fable-5.2": "#257de0",     # categorical slots 1-3, fixed per model
          "anthropic/claude-haiku-5.5": "#f47230",
          "openai/gpt-5.4-mini": "#00b894"}
REF_COLOR, TEXT2 = "#6b6b6b", "#5c5c5c"


def list_n(lname: str) -> int:
    return int(re.search(r"n(\d+)_", lname).group(1))


def keep(lname: str, cond: str, method: str, old: bool) -> bool:
    if cond != "optimal" or method != "explicit" or not lname.startswith("main/"):
        return False
    return lname in N50_LISTS if old else list_n(lname) != 50


def load_scores() -> list[dict]:
    rows = []
    for path, old in ((NEW / "llm_scores.csv", False), (OLD / "llm_scores.csv", True)):
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if r["model"] in LABELS and keep(r["list"], r["condition"], r["method"], old):
                    rows.append(r)
    return rows


def load_replies() -> dict[tuple[str, str], list[dict]]:
    """(model, list) -> final record per call_id (a later success replaces an earlier API error)."""
    out: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for raw_dir, old in ((NEW / "raw", False), (OLD / "raw", True)):
        for f in sorted(raw_dir.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["model"] not in LABELS or not keep(r["list"], r["condition"], r["method"], old):
                    continue
                prev = out[(r["model"], r["list"])].get(r["call_id"])
                if prev is None or prev.get("status") == "api_error":
                    out[(r["model"], r["list"])][r["call_id"]] = r
    return {k: list(v.values()) for k, v in out.items()}


def list_words(lname: str) -> list[str]:
    return json.loads((ROOT / "results" / f"{lname}.json").read_text())["words"]


def is_uniform(p: dict[str, float], words: list[str]) -> bool:
    vals = [p.get(w, 0.0) for w in words]
    return min(vals) > 0 and max(vals) / min(vals) < 1.01


def reply_stats(recs: list[dict], words: list[str]) -> dict:
    answered = [r for r in recs if r.get("status") != "api_error"]
    ok = [r for r in answered if r.get("status") == "ok"]
    return dict(
        n_calls=len(recs), n_answered=len(answered), n_ok=len(ok),
        api_errors=len(recs) - len(answered),
        parse_ok_rate=len(ok) / len(answered) if answered else np.nan,
        uniform_frac=float(np.mean([is_uniform(r["p"], words) for r in ok])) if ok else np.nan,
        length_frac=float(np.mean([r.get("finish_reason") == "length" for r in answered])) if answered else np.nan,
    )


def build_summary() -> list[dict]:
    replies = load_replies()
    per = defaultdict(list)                                   # (model, n) -> per-seed dicts
    for r in load_scores():
        n = list_n(r["list"])
        st = reply_stats(replies.get((r["model"], r["list"]), []), list_words(r["list"]))
        has = r.get("score") not in (None, "")
        per[(r["model"], n)].append(dict(
            list=r["list"],
            score=float(r["score"]) if has else np.nan,
            gain=float(r["gain"]) if has else np.nan,
            ref_gain=float(r["v_star"]) - float(r["v_unif"]),
            tv=float(r["tv"]) if has else np.nan,
            support_frac=float(r["support"]) / n if has else np.nan,
            **st))
    out = []
    for (model, n), seeds in sorted(per.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        row = dict(model=model, label=LABELS[model], n=n, seeds=len(seeds),
                   lists=" ".join(s["list"] for s in seeds))
        for k in ("score", "gain", "ref_gain", "tv", "support_frac"):
            v = np.array([s[k] for s in seeds], dtype=float)
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = (
                round(float(v.mean()), 4), round(float(v.min()), 4), round(float(v.max()), 4))
        tot = {k: sum(s[k] for s in seeds) for k in ("n_calls", "n_answered", "n_ok", "api_errors")}
        oks = [s for s in seeds if s["n_ok"]]
        row.update(tot)
        row["parse_ok_rate"] = round(tot["n_ok"] / tot["n_answered"], 3) if tot["n_answered"] else np.nan
        row["uniform_frac"] = round(sum(s["uniform_frac"] * s["n_ok"] for s in oks) / tot["n_ok"], 3) if tot["n_ok"] else np.nan
        row["length_frac"] = round(sum(s["length_frac"] * s["n_answered"] for s in seeds if s["n_answered"])
                                   / tot["n_answered"], 3) if tot["n_answered"] else np.nan
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def style(ax, ylabel: str) -> None:
    ax.set_xlabel("word list size n", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_xticks([25, 50, 75, 100])
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2)


def plot_metric(summary: list[dict], key: str, ylabel: str, title: str, path: Path, ref: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    ns = sorted({r["n"] for r in summary})
    if ref == "levels":
        ax.axhline(1, color=REF_COLOR, linestyle="--", linewidth=1.2, label="equilibrium host (score 1)")
        ax.axhline(0, color=REF_COLOR, linestyle=":", linewidth=1.2, label="uniform host (score 0)")
    else:
        refs = [next(r["ref_gain_mean"] for r in summary if r["n"] == n) for n in ns]
        ax.plot(ns, refs, color=REF_COLOR, linestyle="--", linewidth=2, marker="s", markersize=6,
                label="equilibrium: V* − V_unif")
        ax.axhline(0, color=REF_COLOR, linestyle=":", linewidth=1.2, label="uniform host (0)")
    ends = []
    for model in LABELS:
        rs = sorted((r for r in summary if r["model"] == model), key=lambda r: r["n"])
        if not rs:
            continue
        x = [r["n"] for r in rs]
        y = np.array([r[f"{key}_mean"] for r in rs])
        lo = y - np.array([r[f"{key}_min"] for r in rs])
        hi = np.array([r[f"{key}_max"] for r in rs]) - y
        ax.errorbar(x, y, yerr=[lo, hi], color=COLORS[model], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, capsize=3, elinewidth=1,
                    label=LABELS[model])
        ends.append([y[-1], LABELS[model], x[-1]])
    style(ax, ylabel)
    lo_y, hi_y = ax.get_ylim()
    gap = 0.05 * (hi_y - lo_y)                               # spread end labels so they never overlap
    ends.sort(reverse=True)
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - gap)
    for ly, text, lx in ends:
        ax.annotate(text, (lx, ly), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(20, 118)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.01, 0.01, "points: mean over 3 random lists; bars: min–max across lists. "
             "Explicit distribution, 'optimal' prompt, 5 replies per list.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    summary = build_summary()
    write_csv(NEW / "list_size_summary.csv", summary)
    plot_metric(summary, "score", "score  (0 = uniform, 1 = equilibrium)",
                "LLM host score vs word list size", NEW / "score_vs_n.png", ref="levels")
    plot_metric(summary, "gain", "gain = V_LLM − V_unif  (extra guesses forced)",
                "LLM host gain vs word list size, with the equilibrium gain", NEW / "gain_vs_n.png",
                ref="equilibrium")
    show = ["label", "n", "score_mean", "score_min", "score_max", "gain_mean", "ref_gain_mean",
            "tv_mean", "support_frac_mean", "uniform_frac", "parse_ok_rate", "length_frac", "n_ok", "n_calls"]
    w = {c: max(len(c), *(len(str(r[c])) for r in summary)) for c in show}
    print("  ".join(c.ljust(w[c]) for c in show))
    for r in summary:
        print("  ".join(str(r[c]).ljust(w[c]) for c in show))
    print(f"\nwrote {NEW / 'list_size_summary.csv'}, score_vs_n.png, gain_vs_n.png")


if __name__ == "__main__":
    main()
