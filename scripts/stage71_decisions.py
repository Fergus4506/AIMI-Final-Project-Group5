"""Read aggregate tables and apply the Stage 7.1 resource and quality gates."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

ROOT = Path("reports/aptos_linear_probe")
MODELS = {
    "M0": (40, "A0"),
    "M1": (100, "A0"),
    "M2": (40, "A1"),
    "M3": (40, "T0"),
    "M4": (40, "T2"),
    "M5": (40, "T2c"),
    "M6": (40, "T5"),
    "M7": (40, "RawT5"),
    "M8": (40, None),
}
SEEDS = ("17", "42", "2026")
SCENARIOS = ("end_to_end", "encoder_reuse", "cache_reuse")
LIMITS = {
    "deployment_mib": ("1.05", "1.10"),
    "full_flops": ("1.05", "1.15"),
    "e2e_p50_ms_b1": ("1.10", "1.20"),
    "e2e_p95_ms_b1": ("1.10", "1.20"),
    "e2e_peak_mib_b1": ("1.10", "1.20"),
    "e2e_peak_mib_b8": ("1.10", "1.20"),
    **{scenario: ("2", "5") for scenario in SCENARIOS},
}
PRIMARY = tuple(metric for metric in LIMITS if metric not in SCENARIOS[1:])
MIB = 1024**2


def read(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def match(rows, **keys):
    selected = [row for row in rows if all(row[key] == str(value) for key, value in keys.items())]
    if len(selected) > 1:
        raise ValueError(f"Duplicate aggregate key: {keys}")
    return selected[0] if selected else {}


def number(row, key, *, minimum=0, inclusive=False):
    try:
        value = Decimal(row.get(key, ""))
    except (InvalidOperation, TypeError):
        return None
    if not value.is_finite() or value < minimum or (value == minimum and not inclusive):
        return None
    return value


def ratio(value, reference):
    return value / reference if value is not None and reference and reference > 0 else None


def aggregate(values, combine=mean):
    return combine(values) if all(value is not None for value in values) else None


def gate(value, metric):
    ideal, maximum = map(Decimal, LIMITS[metric])
    if value is None:
        return "undetermined"
    if value <= ideal:
        return "ideal"
    return "acceptable" if value <= maximum else "review"


def seeds(model):
    return SEEDS[:1] if model == "M1" else SEEDS


def costs(report):
    capacity = read(report / "capacity.csv")
    operations = read(report / "operations.csv")
    inference = read(report / "inference.csv")
    rounds = read(report / "inference_rounds.csv")
    training = read(report / "training_cost.csv")
    values, evidence, pairs = {}, {}, {}
    for model in MODELS:
        rows = [match(capacity, model=model, seed=seed) for seed in seeds(model)]
        size = aggregate([number(row, "serialized_bytes") for row in rows], max)
        values[model] = {"deployment_mib": size / MIB if size else None}
        operations_row = match(operations, method=model, route="full", component="total")
        values[model]["full_flops"] = number(operations_row, "flops")
        evidence[model], pairs[model] = {}, {}
        for metric, batch, field in (
            ("e2e_p50_ms_b1", 1, "p50_ms"),
            ("e2e_p95_ms_b1", 1, "p95_ms"),
            ("e2e_peak_mib_b1", 1, "peak_bytes"),
            ("e2e_peak_mib_b8", 8, "peak_bytes"),
        ):
            key = dict(model=model, seed=17, route="e2e", batch=batch)
            row = match(inference, **key)
            value = number(row, field)
            stable = row.get("unstable") == "0"
            evidence[model][metric] = "observed" if stable else "unstable_or_missing"
            values[model][metric] = value / (MIB if field == "peak_bytes" else 1) if stable and value else None
            pairs[model][metric] = [
                number(match(rounds, **key, round=index), field) for index in range(5)
            ]
        for scenario in SCENARIOS:
            rows = [
                match(training, model=model, seed=seed, scenario=scenario, reuse_n=1)
                for seed in seeds(model)
            ]
            seconds = [number(row, "wall_seconds") for row in rows]
            values[model][scenario] = aggregate(seconds)
            confidence = [row.get("confidence", "missing") for row in rows]
            evidence[model][scenario] = "|".join(sorted(set(confidence)))
            pairs[model][scenario] = seconds
    return values, evidence, pairs


def quality():
    old = ROOT / "stage7/run01"
    metrics = read(old / "val_metrics.csv")
    confusion = read(old / "val_confusion.csv")
    result, detail = {}, []
    for model, (budget, method) in MODELS.items():
        rows = sorted(
            (row for row in metrics if row["budget"] == str(budget) and row["method"] == method),
            key=lambda row: int(row["seed"]),
        )
        if model != "M1" and rows and tuple(row["seed"] for row in rows) != SEEDS:
            raise ValueError(f"Incomplete quality seeds for {model}")
        if len(rows) not in (0, len(seeds(model))):
            raise ValueError(f"Unexpected quality row count for {model}")
        for row in rows:
            detail.append({
                "model": model,
                **row,
                **{
                    f"confusion_{actual}_{predicted}": match(
                        confusion, budget=budget, method=method, seed=row["seed"],
                        actual=actual, predicted=predicted,
                    ).get("count", "")
                    for actual in range(5)
                    for predicted in range(5)
                },
            })
        correct = [int(row["correct"]) for row in rows]
        f1 = [number(row, "macro_f1", inclusive=True) for row in rows]
        result[model] = {
            "validation_status": "stage7_aggregate" if rows else "pending",
            "correct": sum(correct) if rows else None,
            "validation_predictions": 421 * len(rows) if rows else None,
            "accuracy": Decimal(sum(correct)) / (421 * len(rows)) if rows else None,
            "worst_correct": min(correct) if rows else None,
            "macro_f1": aggregate(f1) if rows else None,
            "dr3_hits": sum(int(row["hits_3"]) for row in rows) if rows else None,
            "all_recall_positive": all(
                int(row[f"hits_{grade}"]) > 0 for row in rows for grade in range(5)
            ) if rows else None,
        }
    return result, detail


def paired_support(candidate, reference, required):
    if len(candidate) != len(reference) or any(value is None for value in candidate + reference):
        return False
    return sum(value < baseline for value, baseline in zip(candidate, reference)) >= required


def resource_status(statuses):
    if "review" in statuses:
        return "review"
    if "undetermined" in statuses:
        return "undetermined"
    return "ideal" if set(statuses) == {"ideal"} else "acceptable"


def evaluate(values, evidence, pairs, scores):
    comparisons, summary = [], []
    for model in MODELS:
        statuses, reductions, unresolved, regressions = {}, [], [], []
        for metric in LIMITS:
            value = values[model][metric]
            row = {"model": model, "metric": metric, "value": value}
            for baseline in ("M0", "M1", "M6"):
                reference = values[baseline][metric]
                multiple = ratio(value, reference)
                row[f"ratio_{baseline}"] = multiple
                row[f"delta_{baseline}"] = value - reference if multiple is not None else None
                row[f"percent_change_{baseline}"] = (multiple - 1) * 100 if multiple is not None else None
            statuses[metric] = gate(row["ratio_M0"], metric)
            row["g3"] = statuses[metric]
            row["evidence"] = evidence[model].get(metric, "observed" if value is not None else "missing")
            row["g3_evidence"] = (
                "estimated" if metric in SCENARIOS and "estimated" in (
                    row["evidence"], evidence["M0"].get(metric)
                ) else row["evidence"]
            )
            multiple = row["ratio_M6"]
            row["g4_saving"] = ""
            if metric in PRIMARY and multiple is not None:
                if multiple > Decimal("1.05"):
                    regressions.append(metric)
                if multiple <= Decimal("0.90"):
                    supported = True
                    if metric.startswith("e2e_p50") or metric.startswith("e2e_p95") or metric in SCENARIOS:
                        required = 2 if metric in SCENARIOS else 4
                        supported = paired_support(pairs[model][metric], pairs["M6"][metric], required)
                    if metric in SCENARIOS:
                        combined = row["evidence"] + evidence["M6"].get(metric, "missing")
                        # Require affirmative provenance for both three-seed cost estimates.
                        supported = supported and all(
                            label in {"measured", "historical"}
                            for label in (row["evidence"] + "|" + evidence["M6"][metric]).split("|")
                        )
                    (reductions if supported else unresolved).append(metric)
                    row["g4_saving"] = "supported" if supported else "pending_confirmation"
            comparisons.append(row)
        g3 = resource_status([statuses[metric] for metric in PRIMARY])
        score = scores[model]
        reasons = []
        target = ""
        quality_gate = "pending"
        if model == "M1":
            qualification = "reference"
        elif score["accuracy"] is None:
            qualification = "pending_validation"
            reasons.append("development_validation_pending")
        else:
            correct = score["correct"]
            target = correct >= 1053
            reference = scores["M6"]
            if reference["correct"] is None or score["macro_f1"] is None or reference["macro_f1"] is None:
                quality_gate = "pending"
                reasons.append("quality_reference_incomplete")
            else:
                missed = reference["correct"] - correct
                if not target:
                    reasons.append("below_1053_correct")
                if missed > 6:
                    reasons.append("accuracy_drop_gt_0.50_pp")
                if reference["macro_f1"] - score["macro_f1"] > Decimal("0.01"):
                    reasons.append("macro_f1_drop_gt_1_pp")
                if not score["all_recall_positive"]:
                    reasons.append("zero_class_recall")
                if reference["dr3_hits"] - score["dr3_hits"] > 3:
                    reasons.append("dr3_recall_drop_gt_5_pp")
                quality_gate = "fail" if reasons else ("ideal" if missed <= 3 else "acceptable")
            if g3 not in ("ideal", "acceptable"):
                reasons.append(f"g3_{g3}")
            reasons.extend(f"cost_increase_gt_5pct:{metric}" for metric in regressions)
            if any("estimated" in evidence[item].get("end_to_end", "") for item in (model, "M6")):
                reasons.append("build_cost_estimate_uncertainty")
            if any(ratio(values[model][metric], values["M6"][metric]) is None for metric in PRIMARY):
                reasons.append("g4_cost_comparison_incomplete")
            if not reductions:
                reasons.append("no_confirmed_10pct_saving")
            qualification = "incumbent" if model == "M6" else ("eligible" if not reasons else "not_qualified")
        summary.append({
            "model": model,
            "validation_source": "reports/aptos_linear_probe/stage7/run01/val_metrics.csv" if score["accuracy"] is not None else "",
            **score,
            "matches_full_label_lp": target,
            "quality_gate": quality_gate,
            "g3": g3,
            "g3_build_estimated": any(
                "estimated" in evidence[item].get("end_to_end", "") for item in (model, "M0")
            ),
            "g3_review_metrics": "|".join(metric for metric in PRIMARY if statuses[metric] == "review"),
            "g3_missing_metrics": "|".join(metric for metric in PRIMARY if statuses[metric] == "undetermined"),
            "g4": qualification,
            "confirmed_savings": "|".join(reductions),
            "pending_savings": "|".join(unresolved),
            "g4_reasons": "|".join(reasons),
            "end_to_end_estimated": values[model]["end_to_end"] is not None
            and any(label not in {"measured", "historical"} for label in
                    evidence[model].get("end_to_end", "missing").split("|")),
            **values[model],
        })
    return comparisons, summary


def frontier(points):
    return {
        model for model, (cost, accuracy) in points.items()
        if not any(
            other_cost <= cost and other_accuracy >= accuracy
            and (other_cost < cost or other_accuracy > accuracy)
            for other_cost, other_accuracy in points.values()
        )
    }


def plot(rows, metric, xlabel, path):
    from PIL import Image, ImageDraw, ImageFont

    candidates = {
        row["model"]: (row[metric], row["accuracy"])
        for row in rows
        if row["model"] != "M1" and row[metric] is not None and row["accuracy"] is not None
    }
    efficient = frontier(candidates)
    plotted = [
        row for row in rows if row[metric] is not None and row["accuracy"] is not None
    ]
    missing = [row["model"] for row in rows if row not in plotted]
    image = Image.new("RGB", (1250, 720), "#f2f6f9")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        name = "segoeuib.ttf" if bold else "segoeui.ttf"
        return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)

    ink, muted, grid, green = "#102c46", "#486378", "#dbe5ec", "#087f73"
    title = "Development accuracy and " + xlabel.split(" (")[0].lower()
    draw.text((66, 32), title, font=font(36, True), fill=ink)
    draw.text((66, 87), "Accuracy on the 421-image development set",
              font=font(19), fill=muted)
    left, top, right, bottom = 125, 125, 1175, 495
    draw.rounded_rectangle((left, top, right, bottom), radius=10, fill="white")

    def axis(values, width):
        low, high = min(values), max(values)
        margin = (high - low) * Decimal("0.18") or width
        return low - margin, high + margin

    if plotted:
        xmin, xmax = axis([row[metric] for row in plotted], plotted[0][metric] * Decimal("0.02"))
        ymin, ymax = axis([row["accuracy"] for row in plotted], Decimal("0.01"))

        def coordinate(cost, accuracy):
            return (
                left + float((cost - xmin) / (xmax - xmin)) * (right - left),
                bottom - float((accuracy - ymin) / (ymax - ymin)) * (bottom - top),
            )

        for step in range(6):
            tick = Decimal(step) / 5
            xx, yy = left + float(tick) * (right - left), bottom - float(tick) * (bottom - top)
            draw.line((xx, top, xx, bottom), fill=grid)
            draw.line((left, yy, right, yy), fill=grid)
            draw.text((xx, bottom + 16), f"{xmin + tick * (xmax - xmin):,.4g}",
                      font=font(16), fill=muted, anchor="mt")
            draw.text((left - 14, yy), f"{ymin + tick * (ymax - ymin):.1%}",
                      font=font(16), fill=muted, anchor="rm")
        line = [coordinate(*pair) for pair in sorted({candidates[model] for model in efficient})]
        if len(line) > 1:
            draw.line(line, fill=green, width=3, joint="curve")

        groups = {}
        for row in plotted:
            groups.setdefault((row[metric], row["accuracy"]), []).append(row)
        labels = []
        for (cost, accuracy), group in sorted(groups.items()):
            x, y = coordinate(cost, accuracy)
            prioritized = sorted(
                group, key=lambda row: (row["model"] != "M1", row["model"] != "M6")
            )
            model = prioritized[0]["model"]
            color = green if any(row["model"] in efficient for row in group) else "#688297"
            outline = "#f2991f" if any(row["g4"] == "eligible" for row in group) else "white"
            if model == "M1":
                draw.polygon([(x - 8, y), (x, y - 8), (x + 8, y), (x, y + 8)],
                             fill="#283f5e", outline=outline, width=2)
            elif model == "M6":
                draw.rectangle((x - 7, y - 7, x + 7, y + 7),
                               fill="#883762", outline=outline, width=2)
            else:
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=outline, width=2)
            names = []
            for row in group:
                name = row["model"]
                if row["quality_gate"] in ("ideal", "acceptable"):
                    name += "+"
                if row["g3"] in ("ideal", "acceptable") and not row["g3_build_estimated"]:
                    name += "*"
                if metric == "end_to_end" and row["end_to_end_estimated"]:
                    name += "†"
                names.append(name)
            label = " / ".join(names)
            labels.append((x, y, label))
        occupied = [(x - 9, y - 9, x + 9, y + 9) for x, y, _ in labels]
        label_font = font(17, True)
        for x, y, label in labels:
            width = draw.textlength(label, font=label_font) + 10
            positions = [(x + 11, y - 13), (x - width - 11, y - 13)]
            for offset in (18, -44, 43, -69, 68):
                positions.extend([(x + 11, y + offset), (x - width - 11, y + offset)])
            for xx, yy in positions:
                box = (xx, yy, xx + width, yy + 24)
                if all(
                    box[2] < l or box[0] > r or box[3] < t or box[1] > b
                    for l, t, r, b in occupied
                ) and left <= xx and box[2] <= right and top <= yy and box[3] <= bottom:
                    break
            occupied.append(box)
            draw.line((x, y, min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])),
                      fill="#90a6b6", width=1)
            draw.rounded_rectangle(box, radius=3, fill="white")
            draw.text((xx + 5, yy + 1), label, font=label_font, fill=ink)
    else:
        draw.text(((left + right) // 2, (top + bottom) // 2),
                  "Comparable cost and accuracy are pending", font=font(24),
                  fill=muted, anchor="mm")

    draw.text(((left + right) // 2, 549), xlabel, font=font(21, True), fill=ink, anchor="mt")
    draw.text((66, 598), "●  40% Pareto frontier", font=font(17, True), fill=green)
    draw.text((286, 598), "◆  M1  Full-label reference", font=font(17, True), fill="#283f5e")
    draw.text((550, 598), "■  M6  Incumbent", font=font(17, True), fill="#883762")
    draw.text((753, 598), "Orange outline  Eligible replacement", font=font(17), fill=muted)
    note = "+ Quality gate met     * Resource gate met"
    if metric == "end_to_end":
        note += "     † Estimated build cost"
    draw.text((66, 636), note, font=font(17), fill=muted)
    if missing:
        draw.text((66, 668), "Pending cost or validation  " + ", ".join(missing),
                  font=font(17), fill=muted)
    image.save(path)
    return efficient


def self_test():
    assert gate(Decimal("1.05"), "deployment_mib") == "ideal"
    assert gate(Decimal("1.10"), "deployment_mib") == "acceptable"
    assert gate(Decimal("1.10000000001"), "deployment_mib") == "review"
    assert gate(None, "deployment_mib") == "undetermined"
    assert ratio(Decimal(1), Decimal(0)) is None
    assert aggregate([Decimal(1), None]) is None
    assert number({"field": "NaN"}, "field") is None
    assert frontier({"a": (1, 2), "b": (1, 2), "c": (1, 1), "d": (2, 2), "e": (3, 3)}) == {"a", "b", "e"}
    assert paired_support([1, 1, 1, 1, 3], [2] * 5, 4)
    assert not paired_support([1, 1, 1, None, 1], [2] * 5, 4)
    values = {model: {metric: Decimal(100) for metric in LIMITS} for model in MODELS}
    values["M4"]["deployment_mib"] = Decimal(90)
    scores = {
        model: dict(accuracy=Decimal(1067) / 1263, correct=1067, macro_f1=Decimal("0.6"),
                    dr3_hits=27, all_recall_positive=True)
        for model in MODELS
    }
    scores["M4"].update(correct=1061, macro_f1=Decimal("0.59"), dr3_hits=24)
    scores["M8"]["accuracy"] = None
    evidence = {model: {} for model in MODELS}
    _, summary = evaluate(values, evidence, evidence, scores)
    assert summary[4]["g4"] == "eligible"
    assert summary[8]["g4"] == "pending_validation"
    scores["M4"]["correct"] = 1060
    _, summary = evaluate(values, evidence, evidence, scores)
    assert summary[4]["g4"] == "not_qualified"
    print("Decision gate, exact boundaries, missing values and Pareto tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "stage7_1/run01")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    report = args.report_dir
    report.mkdir(parents=True, exist_ok=True)
    scores, quality_rows = quality()
    values, evidence, pairs = costs(report)
    comparisons, summary = evaluate(values, evidence, pairs, scores)
    for metric, xlabel, filename in (
        ("deployment_mib", "Deployment size (MiB)", "pareto_deployment.png"),
        ("e2e_p50_ms_b1", "End-to-end batch 1 median latency (ms)", "pareto_latency.png"),
        ("end_to_end", "From-scratch build time (s)", "pareto_build.png"),
    ):
        efficient = plot(summary, metric, xlabel, report / filename)
        eligible = [row for row in summary if row["g4"] == "eligible" and row[metric] is not None]
        best = min((row[metric] for row in eligible), default=None)
        for row in summary:
            row[f"pareto_{metric}"] = (
                row["model"] in efficient
                if row["model"] != "M1" and row[metric] is not None and row["accuracy"] is not None else ""
            )
            row[f"lowest_eligible_{metric}"] = best is not None and row in eligible and row[metric] == best
    write(report / "decisions.csv", summary)
    write(report / "decisions_resources.csv", comparisons)
    if quality_rows:
        write(report / "decisions_quality.csv", quality_rows)


if __name__ == "__main__":
    main()
