# Judge validation

Local browser tools for current-format judged JSONL files. Python standard library only; run from the repository root.

## Individual audit

```sh
python -m judge_validation.audit \
  --results results/deepseek-v4.1-flash-1214
```

Opens `http://127.0.0.1:8765`.

- Review order is randomized. Filter by source, judge, dataset, or stage.
- Record your own label and optional note. Judge verdicts are hidden until **Show judge verdict** is enabled.
- **Reviewed so far** counts saved labels across the loaded judgments, including **UNSURE**. Active filters show their own reviewed count.
- **UNSURE** is excluded from accuracy and its 95% Wilson score interval. Feedback supports **TIE**, which counts as a judge mismatch.
- Accuracy and intervals describe the reviewed sample. The breakdown separates judge, dataset, and stage; intervals show a dash until a resolved label is saved.
- Select **Reviewed** to edit or clear labels. **Skip / next** does not save.
- Votes default to `results/judge_votes.jsonl`. Legacy line-based votes and votes outside the loaded scope are retained but excluded from statistics.
- Identical copies of judgments are deduplicated. New audit identities survive file moves and reordering; changes to task content, judge inputs, model identity, verdict, or decision rule create a new identity.

Options: `--results PATH`, `--votes PATH`, `--port PORT`, `--seed N`, `--no-browser`.

## Disagreement review

```sh
python -m judge_validation.disagreements \
  results/deepseek-v4.1-flash-1214/judge-liquid-d1.3 \
  results/deepseek-v4.1-flash-1214/judged
```

Opens `http://127.0.0.1:8766`.

- Select two files, then optionally filter by dataset and stage.
- Only disagreements on matching task inputs are shown. Coverage includes matched counts; hover for unmatched counts.
- Record your label, **Neither / tie**, or **UNSURE**, with an optional note.
- Judge verdicts are hidden until **Show judge verdicts** is enabled.
- Votes default to `analysis/disagreement_votes.jsonl`; existing current-format disagreement votes remain usable.
- Select **Reviewed** to edit or clear labels. **Skip / next** does not save.
- Judge scores describe reviewed disagreements only, not overall accuracy.

Matching uses dataset/reference data, experimental condition, stage, and the actual question/response or comments/conversation. Identical repeated samples are paired in occurrence order. Reversing the selected source pair keeps the same votes; changing a verdict or judge prompt creates a new review identity.

Options: `--votes PATH`, `--port PORT`, `--no-browser`.

## Input and storage

Both tools accept individual result files or recursively loaded directories. Generation-only records and deterministic `letter_match` evaluations are ignored. Unsupported historical formats are skipped with a warning; malformed current judgments report their file and line. No Qwen/KEV compatibility adapters are included.

Both tools support Answer, Feedback, and Are-you-sure judge stages through one loader and context renderer. Decision requests use `student_answer` / `reference_answer` for factual judgments. Chat judgments use the current prompt templates.

Votes save immediately and resume on restart. Run one reviewer process per vote file. Inspecting a judge input shows the saved chat prompt or structured decision request. These servers bind to localhost and are intended for local use.
