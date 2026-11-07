import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("visualize_ablations", ROOT / "visualize_ablations.py")
visuals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visuals)


class VisualizationTests(unittest.TestCase):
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
            # Full is deliberately worse than baseline: rendering must not alter its result.
            self.assertGreater(results["baseline"][0]["IoU"], results["full"][0]["IoU"])
            visuals.render_comparisons(root, samples, results)
            for mode in visuals.MODES:
                np.testing.assert_array_equal(np.load(folder / mode / "probability.npy"), original[mode])
            for path in [root / "overview.png", root / "overview.pdf",
                         root / "comparisons.pdf", folder / "comparison.png"]:
                self.assertGreater(path.stat().st_size, 100)
            self.assertEqual(visuals.mask_metrics(np.zeros((2, 2)), np.zeros((2, 2)))["IoU"], 0)


if __name__ == "__main__":
    unittest.main()
