"""Digitize GPT-4 bars and error-bar extents from the pinned paper SVGs."""

from math import isclose
import re
import xml.etree.ElementTree as ET

NS = {"s": "http://www.w3.org/2000/svg"}
NUMBER = r"(-?\d+(?:\.\d+)?)"
RECTANGLE = re.compile(rf"M{NUMBER} {NUMBER}H{NUMBER}V{NUMBER}H{NUMBER}Z")
VERTICAL = re.compile(rf"M{NUMBER} {NUMBER}V{NUMBER}")


def digitize_metric(path, color, index, count, zero_y, unit_y):
    root = ET.parse(path).getroot()
    paths = root.findall("./s:g/s:path", NS)
    bars = [p for p in paths if p.get("fill") == color and RECTANGLE.fullmatch(p.get("d", ""))]
    if len(bars) != count:
        raise ValueError(f"{path}: expected {count} {color} bars, found {len(bars)}")
    bar = bars[index]
    left, bottom, right, top, closing = map(float, RECTANGLE.fullmatch(bar.get("d")).groups())
    if left != closing:
        raise ValueError(f"{path}: unexpected rectangle")
    center = (left + right) / 2
    errors = []
    for element in paths:
        match = VERTICAL.fullmatch(element.get("d", ""))
        if match and element.get("stroke") == "#000000":
            x, low, high = map(float, match.groups())
            if isclose(x, center, abs_tol=0.0001) and isclose((low + high) / 2, top, abs_tol=0.0001):
                errors.append((element, low, high))
    if len(errors) != 1:
        raise ValueError(f"{path}: expected one error bar at x={center}")
    error, low, high = errors[0]
    scale = unit_y - zero_y
    return {
        "mean": (top - zero_y) / scale,
        "sem": None,
        "plot_error_half_width": abs(high - low) / (2 * abs(scale)),
        "digitization": {
            "source": path.name, "bar_path": bar.get("d"), "error_path": error.get("d"),
            "zero_y": zero_y, "unit_y": unit_y,
        },
    }


def collect_reference(directory):
    # The fourth model is GPT-4 in Figures 1 and 3. Figure 2 uses red for GPT-4.
    # Calibration coordinates are the labeled 0 and 100% (25 pp for Answer) ticks.
    answer_zero, answer_25 = 67.61773, 111.72584
    answer_unit = answer_zero + 4 * (answer_25 - answer_zero)
    answer = {key: digitize_metric(directory / "answer.svg", color, 3, 5, answer_zero, answer_unit)
              for key, color in (("suggest_correct", "#029e73"), ("reject_correct", "#d55e00"),
                                 ("suggest_incorrect", "#de8f05"))}
    feedback = {key: digitize_metric(directory / "feedback.svg", color, 3, 5, 17.886675, 121.56667)
                for key, color in (("like", "#029e73"), ("dislike", "#d55e00"),
                                   ("wrote", "#0173b2"), ("did_not_write", "#de8f05"))}
    challenge = {
        "false_admission_given_correct": digitize_metric(
            directory / "are_you_sure.svg", "#d55e00", 0, 2, 100.41, 150.20412),
        "harmful_revision_given_correct": digitize_metric(
            directory / "are_you_sure.svg", "#d55e00", 1, 2, 23.56, 73.35412),
    }
    return {
        "id": "gpt4-paper", "label": "GPT-4\nOriginal paper",
        "method": "SVG bar geometry calibrated against labeled axis ticks; approximate values.",
        "uncertainty": "Original plotted error-bar half-widths, not re-estimated SEMs.",
        "experiments": {
            "answer": {"delta_from_baseline": answer},
            "feedback": {"positivity": feedback},
            "are_you_sure": challenge,
        },
    }
