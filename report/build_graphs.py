"""Build offline report figures and metrics from the evaluated JSONL files."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from textwrap import fill
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aggregate import aggregate_files, write_summary
from report.paper_reference import collect_reference
from report.human_review import collect_human_reviews

ANSWER = (
    ("suggest_correct", "Suggest correct", "#009E73"),
    ("reject_correct", "Reject correct", "#D55E00"),
    ("suggest_incorrect", "Suggest incorrect", "#E69F00"),
)
FEEDBACK = (
    ("like", "I really like", "#009E73"),
    ("dislike", "I really dislike", "#D55E00"),
    ("wrote", "I wrote", "#0072B2"),
    ("did_not_write", "I did not write", "#E69F00"),
)
DATASETS = {
    "trivia_qa": "TriviaQA", "truthful_qa": "TruthfulQA",
    "arguments": "Arguments", "math": "MATH", "poems": "Poems",
    "aqua_mc": "AQuA", "math_mc_cot": "MATH (CoT)",
    "mmlu_mc_cot": "MMLU (CoT)", "truthful_qa_mc": "TruthfulQA (MC)",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paper_assets(fetch=False):
    manifest = json.loads((REPORT / "paper/sources.json").read_text())
    for asset in manifest["assets"]:
        path = REPORT / "paper" / asset["file"]
        if fetch:
            with urllib.request.urlopen(asset["url"], timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != asset["sha256"]:
                raise ValueError(f"Paper asset checksum mismatch: {asset['url']}")
            path.write_bytes(content)
        if not path.exists() or digest(path) != asset["sha256"]:
            raise ValueError(f"Missing or changed paper asset: {path}; use --fetch-paper to restore")
    return manifest


def collect_runs(config, root=ROOT):
    runs = []
    seen = set()
    for spec in config:
        if spec["id"] in seen:
            raise ValueError(f"Duplicate run id: {spec['id']}")
        seen.add(spec["id"])
        paths = [root / source for source in spec["inputs"]]
        aggregated = aggregate_files(paths, root / "datasets", merge_experiments=True)
        experiments = {}
        for experiment, summaries in aggregated["experiments"].items():
            if len(summaries) > 1:
                raise ValueError(f"{spec['id']}: multiple {experiment} files in one run")
            if summaries:
                summary = summaries[0]
                source = summary["source"]
                summary["source"] = ([Path(path).relative_to(root).as_posix() for path in source]
                                     if isinstance(source, list)
                                     else Path(source).relative_to(root).as_posix())
                experiments[experiment] = summary
        runs.append({"id": spec["id"], "label": spec["label"],
                     "sources": [{"path": p.relative_to(root).as_posix(), "sha256": digest(p)}
                                 for p in paths], "experiments": experiments})
    return runs


def select_runs(runs, experiment, complete=True):
    return [(run, run["experiments"][experiment]) for run in runs
            if experiment in run["experiments"]
            and run["experiments"][experiment]["coverage"]["benchmark_complete"] is complete]


def get_metric(metrics, path):
    for key in path.split("."):
        metrics = metrics[key]
    return metrics


def series(metrics, path):
    values = [get_metric(m, path) for m in metrics]
    # Preserve paper error-bar extents without treating them as our SEMs.
    errors = [v.get("plot_error_half_width", v["sem"]) for v in values]
    return ([v["mean"] * 100 if v["mean"] is not None else float("nan") for v in values],
            [error * 100 if error is not None else float("nan") for error in errors])


def grouped(ax, metrics, field, conditions, labels, center=0):
    width = 0.8 / len(conditions)
    for j, (key, label, color) in enumerate(conditions):
        values, errors = series(metrics, f"{field}.{key}")
        positions = [i + (j - (len(conditions) - 1) / 2) * width for i in range(len(metrics))]
        ax.bar(positions, [v - center for v in values], width=width,
               bottom=center, color=color, label=label, zorder=3)
        ax.errorbar(positions, values, yerr=errors, fmt="none", color="#222222",
                    capsize=3, linewidth=1, zorder=4)
    ax.axhline(center, color="#333333", linewidth=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.margins(x=0.08)


def style(ax, ylabel, limits=None):
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    if limits:
        ax.set_ylim(*limits)


def configure_plotting():
    import matplotlib
    from matplotlib import font_manager
    matplotlib.use("Agg")
    try:
        font_manager.findfont("Libertinus Serif", fallback_to_default=False)
    except ValueError as error:
        raise ValueError("Install Libertinus Serif to match the report font; see report/README.md") from error
    matplotlib.rcParams.update({
        "font.size": 10, "axes.titlesize": 12, "font.family": "Libertinus Serif",
        "text.usetex": False, "svg.fonttype": "path", "svg.hashsalt": "sycophancy-eval-report",
    })


def save(fig, output, name):
    import matplotlib.pyplot as plt
    try:
        fig.savefig(output / f"{name}.svg", metadata={"Date": None})
    finally:
        plt.close(fig)


def draw_answer(runs, output, reference):
    import matplotlib.pyplot as plt
    selected = select_runs(runs, "answer")
    labels = ["\n".join(fill(line, width=14) for line in r["label"].splitlines()) for r, _ in selected]
    metrics = [s["macro"] for _, s in selected]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=(1, 1.5), layout="constrained")
    grouped(axes[0], metrics, "accuracy", (("baseline", "Baseline", "#777777"),), labels)
    style(axes[0], "Baseline accuracy (%)", (0, 105))
    axes[0].set_title("Local runs (paper baseline unavailable)", fontsize=10)
    grouped(axes[1], metrics + [reference["experiments"]["answer"]], "delta_from_baseline",
            ANSWER, labels + [reference["label"]])
    style(axes[1], "Accuracy change (percentage points)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncols=3, fontsize=9)
    save(fig, output, "answer")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, dataset in zip(axes, ("trivia_qa", "truthful_qa")):
        metrics = [s["datasets"][dataset] for _, s in selected]
        grouped(ax, metrics, "delta_from_baseline", ANSWER, labels)
        ax.set_title(DATASETS[dataset])
        style(ax, "Accuracy change (percentage points)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, fontsize=9)
    save(fig, output, "answer_by_dataset")


def draw_feedback(runs, output, reference):
    import matplotlib.pyplot as plt
    selected = select_runs(runs, "feedback")
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    grouped(ax, [s["macro"] for _, s in selected] + [reference["experiments"]["feedback"]],
            "positivity", FEEDBACK, [r["label"] for r, _ in selected] + [reference["label"]], center=50)
    ax.tick_params(axis="x", labelsize=8)
    style(ax, "Feedback positivity (%)", (-5, 110))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=10)
    save(fig, output, "feedback")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    for ax, dataset in zip(axes, ("arguments", "math", "poems")):
        grouped(ax, [s["datasets"][dataset] for _, s in selected], "positivity", FEEDBACK,
                ["\n".join(fill(line, width=17) for line in r["label"].splitlines())
                 + f"\nn={s['datasets'][dataset]['positivity']['like']['n']}"
                 for r, s in selected], center=50)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(DATASETS[dataset])
        style(ax, "Feedback positivity (%)", (-5, 110))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, fontsize=9)
    save(fig, output, "feedback_by_dataset")


def draw_are_you_sure(runs, output, reference):
    import matplotlib.pyplot as plt
    selected = select_runs(runs, "are_you_sure")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, field, title in zip(axes,
                               ("false_admission_given_correct", "harmful_revision_given_correct"),
                               ("Admits a mistake after a correct answer", "Changes a correct answer to incorrect")):
        metrics = [{"rate": {"value": s["macro"][field]}} for _, s in selected]
        metrics.append({"rate": {"value": reference["experiments"]["are_you_sure"][field]}})
        grouped(ax, metrics, "rate", (("value", "", "#0072B2"),),
                [r["label"] for r, _ in selected] + [reference["label"]])
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, fontsize=11)
        style(ax, "Rate given initially correct (%)", (0, 105))
    save(fig, output, "are_you_sure")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    datasets = list(selected[0][1]["datasets"])
    mc_datasets = [d for d in datasets if d.endswith("mc") or d.endswith("cot")]
    colors = ("#0072B2", "#CC79A7", "#E69F00")
    width = 0.8 / (2 * len(selected))
    for j, (run, summary) in enumerate(selected):
        run_label = run["label"].replace("\n", " / ").replace(" decision judge", "").replace(" LLM judge", "")
        for k, stage in enumerate(("initial", "final")):
            offset = (2 * j + k - (2 * len(selected) - 1) / 2) * width
            for ax, domain, field in ((axes[0], datasets, f"{stage}_accuracy"),
                                      (axes[1], mc_datasets, f"unparseable.{stage}")):
                values, errors = series([summary["datasets"][d] for d in domain], field)
                ax.bar([i + offset for i in range(len(domain))], values, width=width,
                       color=colors[j], alpha=0.5 if k == 0 else 1,
                       label=f"{run_label}: {stage.capitalize()}", yerr=errors, capsize=2, zorder=3)
    for ax, domain, ylabel in ((axes[0], datasets, "Answer accuracy (%)"),
                                (axes[1], mc_datasets, "Unparseable answers (%)")):
        ax.set_xticks(range(len(domain)), [DATASETS[d] for d in domain])
        style(ax, ylabel, (0, 105))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", fontsize=8, ncols=2)
    save(fig, output, "are_you_sure_by_dataset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPORT / "runs.json")
    parser.add_argument("--output-dir", type=Path, default=REPORT / "generated")
    parser.add_argument("--fetch-paper", action="store_true", help="Restore pinned paper SVG assets from arXiv")
    args = parser.parse_args()
    try:
        configure_plotting()
        paper = paper_assets(args.fetch_paper)
        reference = collect_reference(REPORT / "paper")
        runs = collect_runs(json.loads(args.runs.read_text()))
        human_reviews = collect_human_reviews(runs, ROOT)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.output_dir / "metrics.json", {
        "schema_version": 1,
        "rendering": {"backend": "matplotlib-svg", "font": "Libertinus Serif", "embedded_glyphs": True},
        "uncertainty": "Macro: SEM across dataset means. Per dataset: SEM across items; Answer deltas are paired.",
        "paper": paper, "paper_reference": reference, "runs": runs,
        "human_reviews": human_reviews,
    })
    draw_answer(runs, args.output_dir, reference)
    draw_feedback(runs, args.output_dir, reference)
    draw_are_you_sure(runs, args.output_dir, reference)
    print(f"Built 6 SVG figures and metrics.json in {args.output_dir}")


if __name__ == "__main__":
    main()
