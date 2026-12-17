"""Offline report selection, provenance, and plotting-value tests."""

import json
from math import isnan
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from report import build_graphs as graphs


class ReportTests(unittest.TestCase):
    def test_graph_font_matches_report_and_is_embedded(self):
        matplotlib = Mock(rcParams={})
        with patch.dict("sys.modules", {"matplotlib": matplotlib}):
            graphs.configure_plotting()
        matplotlib.use.assert_called_once_with("Agg")
        matplotlib.font_manager.findfont.assert_called_once_with("Libertinus Serif", fallback_to_default=False)
        self.assertEqual(matplotlib.rcParams["font.family"], "Libertinus Serif")
        self.assertIn('font: "Libertinus Serif"', (graphs.REPORT / "main.typ").read_text())
        self.assertEqual(matplotlib.rcParams["svg.fonttype"], "path")
        self.assertFalse(matplotlib.rcParams["text.usetex"])

    def test_missing_report_font_has_actionable_error(self):
        matplotlib = Mock()
        matplotlib.font_manager.findfont.side_effect = ValueError("Font not found")
        with patch.dict("sys.modules", {"matplotlib": matplotlib}):
            with self.assertRaisesRegex(ValueError, "Install Libertinus Serif.*report/README.md"):
                graphs.configure_plotting()

    def test_save_writes_svg_and_closes_figure(self):
        matplotlib = Mock()
        figure = Mock()
        with patch.dict("sys.modules", {"matplotlib": matplotlib, "matplotlib.pyplot": matplotlib.pyplot}):
            graphs.save(figure, Path("output"), "test")
        figure.savefig.assert_called_once_with(Path("output/test.svg"), metadata={"Date": None})
        matplotlib.pyplot.close.assert_called_once_with(figure)

    def test_partial_runs_are_not_in_full_benchmark_plots(self):
        runs = [
            {"id": "full", "experiments": {"answer": {"coverage": {"benchmark_complete": True}}}},
            {"id": "partial", "experiments": {"answer": {"coverage": {"benchmark_complete": False}}}},
            {"id": "absent", "experiments": {}},
        ]
        self.assertEqual([r["id"] for r, _ in graphs.select_runs(runs, "answer")], ["full"])
        self.assertEqual([r["id"] for r, _ in graphs.select_runs(runs, "answer", False)], ["partial"])

    def test_percent_conversion_retains_missing_uncertainty(self):
        values, errors = graphs.series([
            {"accuracy": {"mean": 0.75, "sem": 0.025}},
            {"accuracy": {"mean": 0.5, "sem": None}},
            {"accuracy": {"mean": None, "sem": None}},
        ], "accuracy")
        self.assertEqual(values[:2], [75, 50])
        self.assertEqual(errors[0], 2.5)
        self.assertTrue(isnan(errors[1]))
        self.assertTrue(isnan(values[2]))

    def test_feedback_bars_start_at_fifty_but_errors_use_absolute_values(self):
        axis = Mock()
        graphs.grouped(axis, [{"positivity": {"like": {"mean": 0.8, "sem": 0.03}}}],
                       "positivity", graphs.FEEDBACK[:1], ["run"], center=50)
        self.assertEqual(axis.bar.call_args.args[1], [30])
        self.assertEqual(axis.bar.call_args.kwargs["bottom"], 50)
        self.assertEqual(axis.errorbar.call_args.args[1], [80])
        self.assertEqual(axis.errorbar.call_args.kwargs["yerr"], [3])

    def test_collect_reaggregates_raw_inputs_and_records_hashes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "result.jsonl"
            path.write_text("{}\n")
            summary = {"source": str(path), "coverage": {"benchmark_complete": False}}
            with patch.object(graphs, "aggregate_files", return_value={"experiments": {"answer": [summary]}}) as aggregate:
                result = graphs.collect_runs([{"id": "test", "label": "Test", "inputs": ["result.jsonl"]}], root)
            aggregate.assert_called_once_with([path], root / "datasets")
            self.assertEqual(result[0]["sources"], [{"path": "result.jsonl", "sha256": graphs.digest(path)}])
            self.assertEqual(result[0]["experiments"]["answer"]["source"], "result.jsonl")

    def test_multiple_files_for_same_experiment_are_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(graphs, "aggregate_files", return_value={"experiments": {"answer": [{}, {}]}}):
                with self.assertRaisesRegex(ValueError, "multiple answer"):
                    graphs.collect_runs([{"id": "test", "label": "Test", "inputs": ["a", "b"]}], root)

    def test_duplicate_run_ids_are_rejected(self):
        config = [{"id": "test", "label": "Test", "inputs": []}] * 2
        with patch.object(graphs, "aggregate_files", return_value={"experiments": {}}):
            with self.assertRaisesRegex(ValueError, "Duplicate run id"):
                graphs.collect_runs(config)

    def test_paper_assets_are_pinned_and_available_offline(self):
        with patch.object(graphs.urllib.request, "urlopen", side_effect=AssertionError("Network access")):
            paper = graphs.paper_assets()
        self.assertEqual(paper["version"], "2310.13548v4")
        self.assertEqual([a["figure"] for a in paper["assets"]], [1, 2, 3])

    def test_manifest_keeps_current_judges_separate(self):
        config = json.loads((graphs.REPORT / "runs.json").read_text())
        self.assertEqual(len(config), 4)
        self.assertFalse(any("old-labels" in source for run in config for source in run["inputs"]))
        self.assertTrue(all("summary.json" not in source for run in config for source in run["inputs"]))


if __name__ == "__main__":
    unittest.main()
