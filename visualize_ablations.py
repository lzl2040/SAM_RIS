#!/usr/bin/env python
"""Compare four checkpoints on fixed image/expression pairs, without outcome-based selection."""

import argparse
import copy
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np


MODES = ("baseline", "mma_only", "tmfm_only", "full")
MATCHED_KEYS = (
    "qformer_grad", "model_cfg", "blip2_vit_model", "blip2_path", "dataset",
    "splitBy", "image_size", "seed", "val_dataset", "val_split_by",
    "exclude_eval_images", "lr", "weight_decay", "num_epochs", "batch_size",
    "grad_accumulation_steps", "world_size",
)


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory; existing reports are never overwritten.")
    parser.add_argument("--checkpoint_name", default="ris_sam_model_best_oiou.pth")
    parser.add_argument("--dataset", choices=["refcoco", "refcoco+", "refcocog"], default="refcoco")
    parser.add_argument("--split", default="val")
    parser.add_argument("--split_by", choices=["unc", "umd", "google"], default=None)
    parser.add_argument("--samples", type=int, default=12,
                        help="Uniformly sample objects, then one expression per object, before inference.")
    parser.add_argument("--sample_seed", type=int, default=20261107)
    parser.add_argument("--sample_manifest", type=Path,
                        help="Reuse samples.json from a previous run; no result-based selection.")
    parser.add_argument("--refer_data_root", default=os.environ.get("REFER_DATA_ROOT", "/data2/lizuolei/data/coco"))
    parser.add_argument("--pretrain_root", default=os.environ.get("PRETRAIN_WEIGHT_ROOT", "/data2/lizuolei/weights/pretrained"))
    parser.add_argument("--blip2_path", default=os.environ.get("BLIP2_PATH"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--amp", action="store_true", help="Optional AMP, identical for all four models.")
    parser.add_argument("--no_render", action="store_true",
                        help="Save all predictions and metrics without large candidate-set figures.")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    return args


def checkpoint_paths(root, filename):
    result = {}
    for mode in MODES:
        candidates = list(root.glob(f"*_{mode}_*/{filename}"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one {mode} checkpoint, found: {candidates}")
        result[mode] = candidates[0]
    return result


def verify_configs(configs):
    reference = configs["full"]
    for mode in MODES:
        config = configs[mode]
        if config.get("ablation") != mode:
            raise ValueError(f"Wrong ablation checkpoint for {mode}")
        for key in MATCHED_KEYS:
            if key not in config or config[key] != reference.get(key):
                raise ValueError(f"Unmatched training setting for {mode}: {key}")
        expected = reference.get("tmfm_output") if mode in ("full", "tmfm_only") else None
        if config.get("tmfm_output") != expected:
            raise ValueError(f"Unmatched TMFM output for {mode}")


def select_samples(dataset, count, seed, supplied=None):
    indices = {int(ref_id): index for index, ref_id in enumerate(dataset.ref_ids)}
    rng = np.random.default_rng(seed)
    if supplied is None:
        picked = rng.choice(len(dataset), size=min(count, len(dataset)), replace=False)
        supplied = [{"ref_id": int(dataset.ref_ids[index]),
                     "caption_index": int(rng.integers(len(dataset.captions[index])))}
                    for index in sorted(picked)]
    if not supplied:
        raise ValueError("No samples selected")
    selected = []
    seen = set()
    for record in supplied:
        ref_id, caption_index = int(record["ref_id"]), int(record["caption_index"])
        index = indices[ref_id]
        captions = dataset.captions[index]
        if not 0 <= caption_index < len(captions):
            raise ValueError(f"Invalid caption index for ref {ref_id}")
        pair = (ref_id, caption_index)
        if pair in seen:
            raise ValueError(f"Duplicate sample: {pair}")
        seen.add(pair)
        caption = captions[caption_index]
        if "caption" in record and record["caption"] != caption:
            raise ValueError(f"Caption changed for ref {ref_id}")
        image_id = int(dataset.refer.Refs[ref_id]["image_id"])
        if "image_id" in record and int(record["image_id"]) != image_id:
            raise ValueError(f"Image changed for ref {ref_id}")
        selected.append({"ref_id": ref_id, "image_id": image_id,
                         "caption_index": caption_index, "caption": caption})
    return selected


def mask_metrics(probability, target):
    predicted = probability > 0.5
    target = target.astype(bool)
    intersection = int(np.logical_and(predicted, target).sum())
    union = int(np.logical_or(predicted, target).sum())
    return {"intersection": intersection, "union": union,
            "IoU": intersection / union if union else 0.0}


def sample_directory_name(sample):
    prefix = f"{sample['dataset'].replace('+', 'p')}_" if "dataset" in sample else ""
    return f"{prefix}ref_{sample['ref_id']}_caption_{sample['caption_index']}"


def render_comparisons(output, samples, results, alpha=0.45):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    import textwrap

    # ScalarMappable uses the same normalization for every sample and model.
    cmap = plt.get_cmap("viridis")
    scalar = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap)
    labels = ("Image", "GT", "Baseline", "MMA only", "TMFM only", "Full")
    ratios = []
    for sample in samples:
        folder = output / sample_directory_name(sample)
        with Image.open(folder / "image.png") as source:
            ratios.extend([source.height / source.width, 0.13])
    overview = plt.figure(figsize=(14, 2.25 * sum(ratios) + 0.4))
    grid = overview.add_gridspec(len(samples) * 2, 6, height_ratios=ratios,
                                hspace=0.015, wspace=0.015)
    with PdfPages(output / "comparisons.pdf") as pdf:
        for row, sample in enumerate(samples):
            folder = output / sample_directory_name(sample)
            image = np.array(Image.open(folder / "image.png").convert("RGB"))
            target = np.array(Image.open(folder / "gt.png")) > 0
            gt_overlay = image.astype(np.float32) / 255.0
            gt_overlay[target] = (1 - alpha) * gt_overlay[target] + alpha * np.array([0., 1., 0.])
            figure, panels = plt.subplots(
                1, 6, figsize=(14, 2.25 * image.shape[0] / image.shape[1] + 0.65),
                squeeze=False)
            axes = [overview.add_subplot(grid[2 * row, column]) for column in range(6)]
            images = [image, gt_overlay]
            for column, mode in enumerate(MODES, 2):
                probability = np.load(folder / mode / "probability.npy")
                heat = cmap(probability)[..., :3]
                images.append((1 - alpha) * image / 255.0 + alpha * heat)
            for column, pixels in enumerate(images):
                for axis in (panels[0, column], axes[column]):
                    axis.imshow(pixels)
                    axis.set_axis_off()
                    if column >= 2:
                        axis.text(
                            0.97, 0.03, f"IoU {results[MODES[column - 2]][row]['IoU'] * 100:.1f}%",
                            transform=axis.transAxes, ha="right", va="bottom",
                            color="white", fontsize=8,
                            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1))
                panels[0, column].set_title(labels[column], fontsize=10)
                if row == 0:
                    axes[column].set_title(labels[column], fontsize=10)
            dataset_label = f'[{sample["dataset"]}] ' if "dataset" in sample else ""
            caption = textwrap.fill(f'({row + 1}) {dataset_label}"{sample["caption"]}"', width=145)
            caption_axis = overview.add_subplot(grid[2 * row + 1, :])
            caption_axis.set_axis_off()
            caption_axis.text(0.5, 0.5, caption, ha="center", va="center", fontsize=10)
            figure.subplots_adjust(left=0.005, right=0.94, top=0.86, bottom=0.17, wspace=0.015)
            figure.text(0.47, 0.04, caption, ha="center", fontsize=10)
            figure.colorbar(scalar, cax=figure.add_axes([0.955, 0.2, 0.008, 0.6]))
            figure.savefig(folder / "comparison.png", dpi=150, bbox_inches="tight")
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
        overview.subplots_adjust(left=0.005, right=0.94, top=0.97, bottom=0.005)
        overview.colorbar(scalar, cax=overview.add_axes([0.955, 0.2, 0.008, 0.6]),
                         label="Foreground probability (not attention)")
        overview.savefig(output / "overview.png", dpi=150, bbox_inches="tight")
        overview.savefig(output / "overview.pdf", bbox_inches="tight")
        plt.close(overview)


def main():
    cli = options(sys.argv[1:])
    for key in ("weights_root", "output", "sample_manifest"):
        if getattr(cli, key) is not None:
            setattr(cli, key, getattr(cli, key).resolve())
    for key in ("refer_data_root", "pretrain_root", "blip2_path"):
        if getattr(cli, key):
            setattr(cli, key, str(Path(getattr(cli, key)).resolve()))
    os.environ["PRETRAIN_WEIGHT_ROOT"] = cli.pretrain_root
    os.chdir(Path(__file__).resolve().parent)

    import torch
    from PIL import Image
    from args import get_parser
    from config import config2model_path
    from model.SAM2_RIS import SAM2_RIS
    from sam2.build_sam import build_sam2
    from train_with_val import get_dataset, get_transform, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for four-checkpoint model inference")
    device = torch.device(f"cuda:{cli.device}")
    torch.cuda.set_device(device)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("ablation-visuals")
    paths = checkpoint_paths(cli.weights_root, cli.checkpoint_name)
    configs, metadata = {}, {}
    for mode, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        configs[mode] = checkpoint.get("experiment_config") or {}
        metadata[mode] = {
            "path": str(path), "epoch": checkpoint.get("epoch"),
            "recorded_validation": {key: value for key, value in checkpoint.items()
                                    if key.startswith("val_") or key == "best_oIoU"},
            "experiment_config": configs[mode],
        }
        del checkpoint
    verify_configs(configs)
    epochs = {value["epoch"] for value in metadata.values()}
    if len(epochs) > 1:
        logger.warning("Checkpoint epochs differ: %s. These are selected checkpoints, "
                       "not an equal-completed-epoch comparison.", epochs)
    args = get_parser().parse_args([])
    for key, value in configs["full"].items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.blip2_path = cli.blip2_path or str(
        Path(cli.pretrain_root) / Path(configs["full"]["blip2_path"]).name)
    args.dataset = cli.dataset
    args.splitBy = cli.split_by or ("umd" if cli.dataset == "refcocog" else "unc")
    args.refer_data_root = cli.refer_data_root
    args.workers = 0
    transforms, cnn_transforms = get_transform(args)
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]]
        dataset = get_dataset(cli.split, transforms, cnn_transforms, args, eval_mode=True)
    finally:
        sys.argv = old_argv
    supplied = None
    if cli.sample_manifest:
        manifest = json.loads(cli.sample_manifest.read_text())
        if manifest["dataset"] != cli.dataset or manifest["split"] != cli.split or manifest["split_by"] != args.splitBy:
            raise ValueError("Sample manifest belongs to a different evaluation split")
        supplied = manifest["samples"]
    samples = select_samples(dataset, cli.samples, cli.sample_seed, supplied)
    cli.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "dataset": cli.dataset, "split": cli.split, "split_by": args.splitBy,
        "sample_seed": cli.sample_seed if supplied is None else manifest.get("sample_seed"),
        "selection": ("uniform objects and one expression per object, before inference"
                      if supplied is None else "reused externally supplied sample manifest"),
        "sample_manifest_source": str(cli.sample_manifest) if cli.sample_manifest else None,
        "samples": samples, "response": "sigmoid of FP32 low-resolution logits resized to original H,W",
        "interpolation": "bilinear, align_corners=False", "threshold": ">0.5",
        "color_map": "viridis", "color_range": [0, 1], "overlay_alpha": 0.45,
        "ground_truth_display": "green mask overlay on the original image, alpha=0.45",
        "layout": "one shared column-header row; expression below each sample",
        "per_image_normalization": False, "attention_head_or_token_aggregation": "not applicable: output probabilities",
        "amp": cli.amp, "dynamic_multimask_via_stability": True,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
        "checkpoints": metadata,
    }
    (cli.output / "samples.json").write_text(json.dumps(protocol, indent=2) + "\n")
    indices = {int(ref_id): index for index, ref_id in enumerate(dataset.ref_ids)}
    results = {}
    from torch.utils.data._utils.collate import default_collate
    for mode in MODES:
        model_args = copy.copy(args)
        model_args.ablation = mode
        model_args.tmfm_output = configs[mode].get("tmfm_output") or "text"
        set_seed(args.seed)
        backbone = build_sam2(args.model_cfg, config2model_path[args.model_cfg], device=device)
        model = SAM2_RIS(backbone, model_args, device=device).to(device)
        checkpoint = torch.load(paths[mode], map_location="cpu", weights_only=False)
        required = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        required |= {name for name in model.state_dict() if "blip2_qformer.Qformer." in name}
        missing = required - checkpoint["model"].keys()
        if missing:
            raise ValueError(f"Incomplete {mode} checkpoint: {sorted(missing)}")
        incompatible = model.load_state_dict(checkpoint["model"], strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected {mode} checkpoint keys: {incompatible.unexpected_keys}")
        del checkpoint
        model.eval()
        results[mode] = []
        with torch.inference_mode():
            for sample in samples:
                row = dataset[indices[sample["ref_id"]]]
                folder = cli.output / f"ref_{sample['ref_id']}_caption_{sample['caption_index']}"
                folder.mkdir(exist_ok=True)
                image, target = row[6]["raw_imgs"], row[6]["raw_masks"]
                if mode == MODES[0]:
                    Image.fromarray(image).save(folder / "image.png")
                    Image.fromarray((target > 0).astype(np.uint8) * 255).save(folder / "gt.png")
                batch = default_collate([row])
                imgs, cnn, masks, _, blip, raw, _ = batch
                with torch.autocast("cuda", enabled=cli.amp):
                    _, logits, _, _, _ = model(
                        imgs.to(device), cnn.to(device), raw, blip.to(device),
                        masks.to(device), [sample["caption"]], 0, 0, multi_mask=False)
                probability = torch.nn.functional.interpolate(
                    logits.float(), size=target.shape, mode="bilinear",
                    align_corners=False).sigmoid()[0, 0].cpu().numpy()
                if not np.isfinite(probability).all():
                    raise ValueError(f"Non-finite prediction for {mode}, ref {sample['ref_id']}")
                metrics = mask_metrics(probability, target)
                results[mode].append(dict(sample, **metrics))
                destination = folder / mode
                destination.mkdir()
                np.save(destination / "probability.npy", probability)
                Image.fromarray((probability * 255).astype(np.uint8)).save(destination / "probability.png")
                Image.fromarray((probability > 0.5).astype(np.uint8) * 255).save(destination / "mask.png")
                logger.info("%s ref=%d IoU=%.4f", mode, sample["ref_id"], metrics["IoU"])
        del model, backbone
        torch.cuda.empty_cache()
    summary = {}
    for mode, rows in results.items():
        intersection = sum(row["intersection"] for row in rows)
        union = sum(row["union"] for row in rows)
        summary[mode] = {"mIoU": float(np.mean([row["IoU"] for row in rows])),
                         "oIoU": intersection / union if union else 0.0}
    report = {"protocol": protocol, "qualitative_subset_metrics": summary,
              "not_full_dataset_metrics": True, "per_sample": results}
    (cli.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if not cli.no_render:
        render_comparisons(cli.output, samples, results)
    logger.info("Comparison saved to %s; subset metrics: %s", cli.output, summary)


if __name__ == "__main__":
    main()
