import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("visualize_ablations", ROOT / "visualize_ablations.py")
visuals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visuals)
spec = importlib.util.spec_from_file_location("select_ablation_examples", ROOT / "select_ablation_examples.py")
selection = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"visualize_ablations": visuals}):
    spec.loader.exec_module(selection)


class VisualizationTests(unittest.TestCase):
    def test_full_advantage_is_measured_against_strongest_other_and_sorted(self):
        samples = [{"ref_id": i, "caption_index": 0, "caption": str(i)} for i in range(3)]
        report = {"protocol": {"samples": samples}, "per_sample": {}}
        for mode, ious in {"baseline": [.1, .2, .2], "mma_only": [.9, .3, .3],
                           "tmfm_only": [.3, .4, .4], "full": [.8, .46, .7]}.items():
            report["per_sample"][mode] = [dict(sample, IoU=iou) for sample, iou in zip(samples, ious)]
        ranked = selection.rank_examples(report, .05)
        self.assertEqual([row["ref_id"] for row in ranked], [2, 1])
        self.assertAlmostEqual(ranked[0]["gap"], .3)
        self.assertEqual(ranked[0]["strongest_other"], "tmfm_only")
        self.assertEqual(selection.rank_examples(report, .4), [])
        report["per_sample"]["baseline"][0]["caption"] = "different"
        with self.assertRaisesRegex(ValueError, "pairing differs"):
            selection.rank_examples(report, .05)

    def test_checkpoint_discovery_and_matched_training_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in visuals.MODES:
                path = root / f"run_{mode}_all" / "best.pth"
                path.parent.mkdir()
                path.touch()
            self.assertEqual(set(visuals.checkpoint_paths(root, "best.pth")), set(visuals.MODES))
            extra = root / "other_full_all" / "best.pth"
            extra.parent.mkdir()
            extra.touch()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                visuals.checkpoint_paths(root, "best.pth")
        configs = {mode: dict.fromkeys(visuals.MATCHED_KEYS, "matched") for mode in visuals.MODES}
        for mode, config in configs.items():
            config.update(ablation=mode, tmfm_output="text" if mode in ("full", "tmfm_only") else None)
        visuals.verify_configs(configs)
        configs["baseline"]["qformer_grad"] = True
        with self.assertRaisesRegex(ValueError, "qformer_grad"):
            visuals.verify_configs(configs)

    def test_explicit_visual_selection_preserves_order_and_original_files(self):
        samples = [{"ref_id": ref, "caption_index": 0, "caption": str(ref)} for ref in (1, 2, 3)]
        samples.append({"ref_id": 3, "caption_index": 1, "caption": "alternate expression"})
        samples.append({"ref_id": 3, "caption_index": 1, "caption": "different dataset",
                        "dataset": "refcoco+"})
        report = {"protocol": {"samples": samples}, "per_sample": {
            mode: [dict(sample, IoU=value) for sample in samples]
            for mode, value in {"baseline": .1, "mma_only": .2, "tmfm_only": .3, "full": .8}.items()
        }}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "results.json"
            report_path.write_text(json.dumps(report))
            for sample in samples:
                folder = root / visuals.sample_directory_name(sample)
                folder.mkdir()
                (folder / "unchanged.txt").write_text(sample["caption"])
            output = root / "selected"
            argv = ["select", "--report", str(report_path), "--output", str(output),
                    "--sample_keys", "refcoco+:3:1", "1:0"]
            with patch.object(sys, "argv", argv), patch.object(selection, "render_comparisons"):
                selection.main()
            selected = json.loads((output / "results.json").read_text())
            self.assertEqual([row["ref_id"] for row in selected["protocol"]["samples"]], [3, 1])
            self.assertEqual(selected["protocol"]["manually_ordered_sample_keys"], ["refcoco+:3:1", "1:0"])
            self.assertEqual((output / "refcocop_ref_3_caption_1/unchanged.txt").read_text(), "different dataset")
            self.assertEqual(json.loads(report_path.read_text()), report)
            for key in ("999:0", "3:1"):
                with patch.object(sys, "argv", argv[:-2] + [key]), \
                        patch("sys.stderr"), self.assertRaises(SystemExit):
                    selection.main()

    def test_fixed_pairs_and_reused_manifest_cannot_change_expression(self):
        dataset = SimpleNamespace(
            ref_ids=[10, 20, 30], captions=[["left", "right"], ["small"], ["large"]],
            refer=SimpleNamespace(Refs={10: {"image_id": 1}, 20: {"image_id": 2}, 30: {"image_id": 3}}))
        class Data:
            def __len__(self):
                return 3
        for key, value in vars(dataset).items():
            setattr(Data, key, value)
        dataset = Data()
        picked = visuals.select_samples(dataset, 2, 17)
        self.assertEqual(picked, visuals.select_samples(dataset, 2, 17))
        self.assertEqual(picked, visuals.select_samples(dataset, 2, 999, picked))
        picked[0]["caption"] = "changed"
        with self.assertRaisesRegex(ValueError, "Caption changed"):
            visuals.select_samples(dataset, 2, 17, picked)

    def test_raw_probabilities_masks_and_all_modes_are_preserved_in_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "ref_1_caption_0"
            folder.mkdir()
            Image.fromarray(np.full((4, 6, 3), 100, dtype=np.uint8)).save(folder / "image.png")
            target = np.zeros((4, 6), dtype=np.uint8)
            target[:, :2] = 255
            Image.fromarray(target).save(folder / "gt.png")
            samples = [{"ref_id": 1, "caption_index": 0, "caption": "the object on the left"}]
            results = {}
            original = {}
            for index, mode in enumerate(visuals.MODES):
                destination = folder / mode
                destination.mkdir()
                probability = np.full((4, 6), .1 * index, dtype=np.float32)
                probability[:, :2] = .9 if index == 0 else .4
                original[mode] = probability.copy()
                np.save(destination / "probability.npy", probability)
                results[mode] = [visuals.mask_metrics(probability, target)]
            second = dict(samples[0], ref_id=2, dataset="refcocog")
            shutil.copytree(folder, root / visuals.sample_directory_name(second))
            samples.append(second)
            for mode in visuals.MODES:
                results[mode].append(dict(results[mode][0]))
            # Full is deliberately worse than baseline: rendering must not alter its result.
            self.assertGreater(results["baseline"][0]["IoU"], results["full"][0]["IoU"])
            from matplotlib.figure import Figure
            savefig = Figure.savefig
            rendered = {}

            def capture(figure, path, *args, **kwargs):
                if isinstance(path, Path) and path.name == "overview.png":
                    rendered["titles"] = [axis.get_title() for axis in figure.axes if axis.get_title()]
                    rendered["gt"] = np.asarray(figure.axes[1].images[0].get_array())
                    rendered["texts"] = [text.get_text() for axis in figure.axes for text in axis.texts]
                return savefig(figure, path, *args, **kwargs)

            with patch.object(Figure, "savefig", capture):
                visuals.render_comparisons(root, samples, results)
            self.assertEqual(rendered["titles"],
                             ["Image", "GT", "Baseline", "MMA only", "TMFM only", "Full"])
            self.assertTrue(any("[refcocog]" in text for text in rendered["texts"]))
            np.testing.assert_allclose(rendered["gt"][0, 0],
                                       .55 * np.array([100, 100, 100]) / 255 + .45 * np.array([0, 1, 0]),
                                       atol=1e-7)
            np.testing.assert_allclose(rendered["gt"][0, -1], [100 / 255] * 3, atol=1e-7)
            for mode in visuals.MODES:
                np.testing.assert_array_equal(np.load(folder / mode / "probability.npy"), original[mode])
            for path in [root / "overview.png", root / "overview.pdf",
                         root / "comparisons.pdf", folder / "comparison.png"]:
                self.assertGreater(path.stat().st_size, 100)
            self.assertEqual(visuals.mask_metrics(np.zeros((2, 2)), np.zeros((2, 2)))["IoU"], 0)


if __name__ == "__main__":
    unittest.main()
