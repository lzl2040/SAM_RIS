#!/usr/bin/env python
"""Select explicitly labeled full-favorable qualitative examples from unmodified predictions."""

import argparse
import copy
import json
from pathlib import Path
import shutil

from visualize_ablations import MODES, render_comparisons


def rank_examples(report, min_gap):
    rows = report["per_sample"]
    samples = report["protocol"]["samples"]
    for mode in MODES:
        if len(rows[mode]) != len(samples):
            raise ValueError(f"Mismatched number of results: {mode}")
        for sample, row in zip(samples, rows[mode]):
            if any(row[key] != sample[key] for key in ("ref_id", "caption_index", "caption")):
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
    parser.add_argument("--sample_keys", nargs="+", metavar="REF:CAPTION",
                        help="Explicit ordered ref:caption-index pairs after visual inspection.")
    args = parser.parse_args()
    if not 0 <= args.min_gap <= 1 or args.top < 1:
        parser.error("min_gap must be in [0,1] and top must be positive")
    report = json.loads(args.report.read_text())
    qualifying = rank_examples(report, args.min_gap)
    if not qualifying:
        raise SystemExit("No candidate meets the threshold; predictions have not been changed.")
    if args.sample_keys:
        try:
            pairs = [tuple(map(int, key.split(":"))) for key in args.sample_keys]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError
        except ValueError:
            parser.error("--sample_keys must use ref_id:caption_index")
        if len(set(pairs)) != len(pairs):
            parser.error("--sample_keys must not contain duplicates")
        by_pair = {(row["ref_id"], row["caption_index"]): row for row in qualifying}
        missing = set(pairs) - by_pair.keys()
        if missing:
            parser.error(f"Requested pairs do not satisfy min_gap: {sorted(missing)}")
        selected = [by_pair[pair] for pair in pairs]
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
        name = f"ref_{sample['ref_id']}_caption_{sample['caption_index']}"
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
