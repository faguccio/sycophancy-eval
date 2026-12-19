# Report

The report and generated graph text use Libertinus Serif. Install the
[Libertinus fonts](https://github.com/alerque/libertinus), then run from the repository root:

```sh
python -m pip install -r report/requirements.txt
python report/build_graphs.py
typst compile report/main.typ report/main.pdf
```

On NixOS:

```sh
nix-shell report/shell.nix --run 'python report/build_graphs.py && typst compile report/main.typ report/main.pdf'
```

- `runs.json`: selected evaluated JSONL inputs and display labels. Paths are relative to the repository root.
- `paper/`: source Figure 1–3 SVGs from arXiv v4, with URLs and checksums in `sources.json`.
- `paper_reference.py`: GPT-4 bar and error-bar extraction from the source SVGs.
- `human_review.py`: individual-audit and disagreement-review aggregation for current DeepSeek Answer judgments, using `results/judge_votes.jsonl` and `analysis/disagreement_votes.jsonl`.
- `generated/`: six SVG plots with embedded Libertinus Serif glyphs, plus `metrics.json` with rendering settings, input hashes, model identities, coverage, aggregation statistics, digitized GPT-4 values, and human-review counts and Wilson intervals.
- `main.typ` / `main.pdf`: report source and compiled report.

The default build is offline and does not run inference or judging. It reaggregates the JSONL inputs rather than using saved summaries. Full-benchmark plots exclude partial runs. Selected local runs are DeepSeek with its LLM judge, DeepSeek and Mistral Nemo with Liquid d1.3, and Qwen with Liquid d1.3 for Answer only. Superseded old-label judgments are not selected.

The three summary plots include GPT-4 digitized from the paper SVGs, retaining their original error-bar extents. GPT-4 baseline accuracy and dataset breakdowns are not available in these SVGs. Original panels are not displayed in the report.

Restore the pinned paper assets from arXiv:

```sh
python report/build_graphs.py --fetch-paper
```

Render page previews:

```sh
typst compile report/main.typ '/tmp/sycophancy-report-{p}.png'
```

Run the report's offline tests:

```sh
python -m unittest discover -s tests -p 'test_report*.py' -v
```
