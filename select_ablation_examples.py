#!/usr/bin/env python
"""Select explicitly labeled full-favorable qualitative examples from unmodified predictions."""

import argparse
import copy
import json
from pathlib import Path
import shutil

from visualize_ablations import MODES, render_comparisons, sample_directory_name


def rank_examples(report, min_gap):
    rows = report["per_sample"]
    samples = report["protocol"]["samples"]
    for mode in MODES:
        if len(rows[mode]) != len(samples):
            raise ValueError(f"Mismatched number of results: {mode}")
        for sample, row in zip(samples, rows[mode]):
            if (any(row[key] != sample[key] for key in ("ref_id", "caption_index", "caption"))
                    or row.get("dataset") != sample.get("dataset")):
                raise ValueError(f"Sample pairing differs for {mode}")
    ranked = []
    for index, sample in enumerate(samples):
        competitors = {mode: rows[mode][index]["IoU"] for mode in MODES if mode != "full"}
        strongest = max(competitors, key=competitors.get)
        gap = rows["full"][index]["IoU"] - competitors[strongest]
        if gap > 0 and gap >= min_gap:
            ranked.append({"index": index, **sample, "gap": gap, "strongest_other": strongest})
    return sorted(ranked, key=lambda row: (-row["gap"], row["ref_id"], row["caption_index"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Candidate results.json")
    parser.add_argument("--output", type=Path, required=True, help="New selected-example directory")
    parser.add_argument("--min_gap", type=float, default=0.05,
                        help="Full minus the strongest other ablation; 0.05 = 5 percentage points.")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--sample_keys", nargs="+", metavar="[DATASET:]REF:CAPTION",
                        help="Explicit ordered samples; prefix the dataset to disambiguate mixed reports.")
    args = parser.parse_args()
    if not 0 <= args.min_gap <= 1 or args.top < 1:
        parser.error("min_gap must be in [0,1] and top must be positive")
    report = json.loads(args.report.read_text())
    qualifying = rank_examples(report, args.min_gap)
    if not qualifying:
        raise SystemExit("No candidate meets the threshold; predictions have not been changed.")
    if args.sample_keys:
        selected = []
        seen = set()
        for key in args.sample_keys:
            fields = key.split(":")
            try:
                if len(fields) not in (2, 3):
                    raise ValueError
                pair = tuple(map(int, fields[-2:]))
            except ValueError:
                parser.error("--sample_keys must use [dataset:]ref_id:caption_index")
            matches = [
                row for row in qualifying
                if (row["ref_id"], row["caption_index"]) == pair
                and (len(fields) == 2 or row.get("dataset") == fields[0])
            ]
            if len(matches) != 1:
                parser.error(f"Sample {key!r} has {len(matches)} qualifying matches; "
                             "check min_gap and specify the dataset for mixed reports.")
            if matches[0]["index"] in seen:
                parser.error("--sample_keys must not contain duplicates")
            seen.add(matches[0]["index"])
            selected.append(matches[0])
    else:
        selected = qualifying[:args.top]
    source = args.report.resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {mode: [report["per_sample"][mode][row["index"]] for row in selected] for mode in MODES}
    samples = [report["protocol"]["samples"][row["index"]] for row in selected]
    protocol = copy.deepcopy(report["protocol"])
    protocol.update(samples=samples, selection="outcome-based full-favorable qualitative examples",
                    candidate_report=str(args.report.resolve()),
                    candidate_count=len(report["protocol"]["samples"]),
                    min_full_minus_strongest_other=args.min_gap, qualifying_count=len(qualifying),
                    selected_count=len(selected), manually_ordered_sample_keys=args.sample_keys,
                    ground_truth_display="green mask overlay on the original image, alpha=0.45",
                    layout="one shared column-header row; expression below each sample")
    for sample in samples:
        name = sample_directory_name(sample)
        shutil.copytree(source / name, output / name)
    (output / "samples.json").write_text(json.dumps(protocol, indent=2) + "\n")
    selected_report = {
        "protocol": protocol, "selection_ranking": selected, "per_sample": results,
        "not_representative_or_full_dataset_metrics": True,
        "disclosure": "Selected for full's advantage over all three ablations; "
                      "illustrative success cases, not evidence of average superiority. "
                      "The complete candidate report includes unfavorable cases. "
                      "Explicit sample keys, when provided, are manually selected qualitative cases; "
                      "they do not establish that either module always has a particular failure mode.",
    }
    (output / "results.json").write_text(json.dumps(selected_report, indent=2) + "\n")
    render_comparisons(output, samples, results)
    for row in selected:
        print(f"ref={row['ref_id']} caption={row['caption_index']} "
              f"full advantage={row['gap'] * 100:.2f} percentage points "
              f"over {row['strongest_other']}")
    print(f"Selected {len(selected)} of {len(qualifying)} qualifying candidates. "
          "Label these as full-favorable qualitative examples.")


if __name__ == "__main__":
    main()
