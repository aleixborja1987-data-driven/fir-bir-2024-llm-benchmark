"""Regenerate and verify the FIR/BIR analysis from coded responses and telemetry."""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from analysis.figures import make_cost_figures, make_figures
from analysis.metrics import aggregate, agreement, efficiency
from analysis.supplementary import build
from source_scripts.analysis.bootstrap_ci import run_subset


ROOT = Path(__file__).resolve().parent
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 2026


def reproduce(output, figures):
    published = ROOT / "results" / "tables"
    tables = output / "results" / "tables"
    if tables.resolve() == published.resolve():
        raise ValueError("Please select an output directory separate from the published tables.")
    tables.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data"
    scored = pd.read_csv(data / "official_200_scored_items.csv")
    requests = pd.read_csv(data / "request_records.csv")
    runs = pd.read_csv(data / "run_manifest.csv")
    items = pd.read_csv(data / "all_210_responses_rescored.csv")
    condition_columns = ["condition_id", "replicate", "question_number"]
    if (len(items) != 10080 or len(scored) != 9600 or len(runs) != 24
            or items.duplicated(condition_columns).any()
            or not scored.groupby(["condition_id", "replicate"]).size().eq(200).all()):
        raise ValueError("Unexpected item count or repeated identifiers in the study inputs.")
    official = items.loc[items.included_in_official_200].reset_index(drop=True)
    pd.testing.assert_frame_equal(scored, official, check_dtype=False)
    classification = scored.rescored_status.map({"correct": 1., "incorrect": -1/3, "blank": 0.})
    pd.testing.assert_series_equal(classification, scored.score, check_names=False)
    per_replicate, per_condition = aggregate(scored)
    replicate_agreement, strategy_agreement = agreement(scored)
    replicate_efficiency, condition_efficiency = efficiency(requests, runs, scored, ROOT)
    regenerated = {
        "replicate_summary": per_replicate,
        "condition_summary": per_condition,
        "replicate_agreement": replicate_agreement,
        "strategy_agreement_ac1": strategy_agreement,
        "efficiency_by_replicate": replicate_efficiency,
        "efficiency_by_condition": condition_efficiency,
    }
    fir = scored[scored.exam == "FIR"]
    for subset, frame, item_count in [
        ("official_200", scored, 200),
        ("fir_text_only_180", fir[~fir.has_image], 180),
        ("fir_image_20", fir[fir.has_image], 20),
    ]:
        intervals = run_subset(frame, subset, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
        if not intervals.n_items.eq(item_count).all():
            raise ValueError(f"Unexpected number of items in {subset}.")
        regenerated[f"bootstrap_{subset}"] = intervals
    for name, table in regenerated.items():
        table.to_csv(tables / f"{name}.csv", index=False)
    build(output, requests)
    expected_names = set(regenerated) | {"item_latency_distribution", "paired_sign_tests_and_reductions"}
    for name in sorted(expected_names):
        filename = f"{name}.csv"
        reference = pd.read_csv(published / filename)
        actual = pd.read_csv(tables / filename)
        pd.testing.assert_frame_equal(actual, reference, check_dtype=False, atol=1e-10, rtol=1e-12)
    if figures:
        make_figures(output)
        make_cost_figures(output)
    print(f"Verified {len(expected_names)} tables for {len(per_condition)} conditions and {len(scored):,} scored responses.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Retain regenerated tables in this directory.")
    parser.add_argument("--figures", action="store_true", help="Also regenerate statistical plots under results/figures.")
    args = parser.parse_args()
    if args.output:
        reproduce(args.output.resolve(), args.figures)
    else:
        with tempfile.TemporaryDirectory() as workdir:
            reproduce(Path(workdir), args.figures)


if __name__ == "__main__":
    main()
