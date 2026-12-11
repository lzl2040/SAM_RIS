import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import Workbook
from PIL import Image
import torch
from torch.utils.data import ConcatDataset


ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("prepare_medical", "prepare_medical.py")
dataset_module = load("dataset_medical", "data/dataset_medical.py")


def sheet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    for row in rows:
        book.active.append(row)
    book.save(path)
    book.close()


class MedicalTests(unittest.TestCase):
    def test_trainval_setting_combines_only_training_splits_without_editing_manifests(self):
        def transform(image, mask):
            return torch.zeros(3, 4, 4), torch.tensor(np.array(mask), dtype=torch.long)

        tree = ast.parse((ROOT / "train_with_val.py").read_text())
        definition = next(node for node in tree.body
                          if isinstance(node, ast.FunctionDef) and node.name == "get_dataset")
        namespace = {"ConcatDataset": ConcatDataset}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "train_with_val.py", "exec"), namespace)
        stub = SimpleNamespace(BlipImageTrainProcessor=lambda **kwargs: lambda image: torch.zeros(3, 224, 224))
        with tempfile.TemporaryDirectory() as directory:
            for name, folder in (("qata", "QaTa-COV19"), ("mosmed", "MosMedDataPlus")):
                root = Path(directory) / folder
                (root / "anns").mkdir(parents=True)
                originals = {}
                for split in ("train", "val", "test"):
                    image = f"{split}.png"
                    mask = f"{split}_mask.png"
                    Image.new("L", (4, 4), 123).save(root / image)
                    Image.new("L", (4, 4), 255).save(root / mask)
                    records = [{"image": image, "mask": mask, "captions": [f"{split} lesion"]}]
                    manifest = root / "anns" / f"{split}.json"
                    manifest.write_text(json.dumps(records))
                    originals[manifest] = manifest.read_bytes()
                for setting in ("standard", "trainval_test"):
                    for prompt in ("original", "generic"):
                        with self.subTest(dataset=name, setting=setting, prompt=prompt):
                            args = SimpleNamespace(
                                dataset=name, medical_data_root=directory, image_size=4,
                                medical_split_setting=setting, mosmed_prompt=prompt)
                            with patch.dict(sys.modules, {
                                "data.dataset_medical": dataset_module, "data.dataset_refer_bert": stub,
                            }):
                                train = namespace["get_dataset"]("train", transform, transform, args)
                                test = namespace["get_dataset"](
                                    "test", transform, transform, args, eval_mode=True)
                            parts = train.datasets if isinstance(train, ConcatDataset) else [train]
                            records = [record for part in parts for record in part.records]
                            expected = ["train.png", "val.png"] if setting == "trainval_test" else ["train.png"]
                            self.assertEqual([record["image"] for record in records], expected)
                            self.assertEqual([record["image"] for record in test.records], ["test.png"])
                            self.assertEqual(len(train), len(expected))
                            for index, image in enumerate(expected):
                                caption = ("Segment all pulmonary infection regions in this chest CT image."
                                           if name == "mosmed" and prompt == "generic"
                                           else f"{Path(image).stem} lesion")
                                self.assertEqual(train[index][3], caption)
                            for manifest, original in originals.items():
                                self.assertEqual(manifest.read_bytes(), original)

    def test_test_model_reports_per_image_dice_only_for_medical_data(self):
        class Meter:
            def __init__(self):
                self.values = []
                self.avg = 0.0

            def update(self, value):
                self.values.append(value)
                self.avg = sum(self.values) / len(self.values)

        metrics = load("medical_test_metrics", "utils/metrics.py")
        namespace = {
            "np": np, "torch": torch, "F": torch.nn.functional,
            "os": os, "Image": Image, "AverageMeter": Meter,
            "IoU": metrics.IoU, "tqdm": lambda loader: loader,
            "_set_encoder_focus_cache": lambda *args: False,
            "draw_contours": lambda image, *args: image,
            "overlay_mask_on_image": lambda image, *args, **kwargs: image,
            "cv2": SimpleNamespace(COLOR_BGR2RGB=0, cvtColor=lambda image, _: image),
        }
        tree = ast.parse((ROOT / "test.py").read_text())
        definition = next(node for node in tree.body
                          if isinstance(node, ast.FunctionDef) and node.name == "test_model")
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "test.py", "exec"), namespace)
        predictions = [
            torch.tensor([[[[1, 0], [0, 0]]]]),
            torch.tensor([[[[1, 0], [0, 0]]]]),
            torch.zeros(1, 1, 2, 2),
        ]
        targets = [
            predictions[0],
            torch.tensor([[[[1, 1], [1, 0]]]]),
            predictions[2],
        ]
        image = torch.zeros(1, 3, 2, 2)
        loader = [
            (image, image, target, ["lesion"], image, image,
             {"org_size": torch.tensor([[2, 2]]),
              "raw_masks": target[0], "raw_imgs": torch.zeros(1, 2, 2, 3)})
            for target in targets
        ]
        for dataset in ("qata", "mosmed", "refcoco"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(
                    dataset=dataset, encoder_focus_dir=None, gate_stats_dir=None,
                    visualize_encoder_focus=False, visualize_gate_stats=False,
                    gate_stats_interval=1, controlled_visuals=True,
                )
                model = Mock(side_effect=[
                    (None, (pred.float() * 2 - 1) * 10, None, None, None)
                    for pred in predictions
                ])
                logger = Mock()
                namespace["test_model"](model, loader, "cpu", logger, directory, args)
                final = logger.info.call_args.args[0]
                if dataset == "refcoco":
                    self.assertNotIn("Dice", final)
                else:
                    self.assertIn("Mean Dice is 50.00", final)
                    progress = logger.info.call_args_list[-2].args[0]
                    self.assertIn("Dice: 49.9998", progress)

    def test_mosmed_official_split_pairing_and_overlap_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, prefix in [("train", "Train"), ("val", "Val"), ("test", "Test")]:
                name = f"{split}.png"
                xlsx = f"{prefix}_text_MosMedData{'+' if split == 'test' else ''}.xlsx"
                sheet(root / "annotations" / xlsx, [("Image", "text"), (name, f"{split} lesion")])
                for kind in ["images", "masks"]:
                    path = root / "raw" / kind / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("L", (4, 4), 255).save(path)
            prepare.make_manifests(root, "mosmed")
            record = json.loads((root / "anns/train.json").read_text())[0]
            self.assertEqual(record["captions"], ["train lesion"])
            self.assertEqual(record["image"], "raw/images/train.png")
            self.assertEqual(record["mask"], "raw/masks/train.png")
            sheet(root / "annotations/Val_text_MosMedData.xlsx",
                  [("Image", "text"), ("train.png", "duplicate lesion")])
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                prepare.make_manifests(root, "mosmed")

    def test_qata_id_sheets_are_used_without_random_resplitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sheet(root / "annotations/Train_Val_text_for_Covid19.xlsx",
                  [("Image", "Description"), ("mask_a.png", "left lesion"),
                   ("mask_b.png", "right lesion")])
            sheet(root / "annotations/Train_ID_for_Covid19.xlsx", [("Image",), ("mask_b.png",)])
            sheet(root / "annotations/Val_ID_for_Covid19.xlsx", [("Image",), ("mask_a.png",)])
            sheet(root / "annotations/Test_text_for_Covid19.xlsx",
                  [("Image", "Description"), ("mask_c.png", "test lesion")])
            for version in ["QaTa-COV19-v1", "QaTa-COV19-v2"]:
                raw = root / "raw" / "QaTa-COV19" / version
                raw.mkdir(parents=True)
                for name in ["a", "b", "c"]:
                    Image.new("L", (4, 4), 100).save(raw / f"{name}.png")
                    Image.new("L", (4, 4), 255).save(raw / f"mask_{name}.png")
            prepare.make_manifests(root, "qata")
            train_record = json.loads((root / "anns/train.json").read_text())[0]
            self.assertEqual(train_record["captions"], ["right lesion"])
            self.assertIn("QaTa-COV19-v2", train_record["image"])
            self.assertEqual(json.loads((root / "anns/val.json").read_text())[0]["captions"],
                             ["left lesion"])

    def test_adapter_returns_training_validation_batch_contract(self):
        def transform(image, mask):
            return torch.zeros(3, 4, 4), torch.tensor(np.array(mask), dtype=torch.long)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "QaTa-COV19"
            (root / "anns").mkdir(parents=True)
            Image.new("L", (4, 4), 123).save(root / "image.png")
            Image.fromarray(np.array([[0, 0, 255, 255]] * 4, dtype=np.uint8)).save(root / "mask.png")
            records = [{"image": "image.png", "mask": "mask.png", "captions": ["left opacity"]}]
            (root / "anns/train.json").write_text(json.dumps(records))
            args = SimpleNamespace(medical_data_root=directory, dataset="qata", image_size=4,
                                   mosmed_prompt="generic")
            stub = SimpleNamespace(BlipImageTrainProcessor=lambda **kwargs: lambda image: torch.zeros(3, 224, 224))
            with patch.dict(sys.modules, {"data.dataset_refer_bert": stub}):
                for evaluating in [False, True]:
                    dataset = dataset_module.MedicalReferDataset(
                        args, "train", transform, transform, eval_mode=evaluating)
                    item = dataset[0]
                    self.assertEqual(len(item), 7)
                    self.assertEqual(item[3], "left opacity")
                    self.assertEqual(item[4].shape, (3, 224, 224))
                    self.assertEqual(set(item[2].unique().tolist()), {0, 1})
                    if evaluating:
                        self.assertEqual(item[6]["raw_imgs"].shape, (4, 4, 3))
                        self.assertEqual(item[6]["org_size"].tolist(), [4, 4])
                    else:
                        self.assertEqual(item[6], {})

    def test_generic_mosmed_prompt_is_consistent_across_splits_without_editing_annotations(self):
        def transform(image, mask):
            return torch.zeros(3, 4, 4), torch.tensor(np.array(mask), dtype=torch.long)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "MosMedDataPlus"
            (root / "anns").mkdir(parents=True)
            Image.new("L", (4, 4), 123).save(root / "image.png")
            Image.new("L", (4, 4), 255).save(root / "mask.png")
            args = SimpleNamespace(medical_data_root=directory, dataset="mosmed", image_size=4)
            stub = SimpleNamespace(BlipImageTrainProcessor=lambda **kwargs: lambda image: torch.zeros(3, 224, 224))
            for split in ("train", "val", "test"):
                original = f"Original {split} lesion location."
                records = [{"image": "image.png", "mask": "mask.png", "captions": [original]}]
                manifest = root / "anns" / f"{split}.json"
                manifest.write_text(json.dumps(records))
                for mode in ("original", "generic"):
                    args.mosmed_prompt = mode
                    for evaluating in (False, True):
                        with patch.dict(sys.modules, {"data.dataset_refer_bert": stub}):
                            dataset = dataset_module.MedicalReferDataset(
                                args, split, transform, transform, eval_mode=evaluating)
                        expected = (original if mode == "original" else
                                    "Segment all pulmonary infection regions in this chest CT image.")
                        self.assertEqual(dataset[0][3], expected)
                        self.assertEqual(dataset.records[0]["captions"], [original])
                        self.assertEqual(json.loads(manifest.read_text()), records)


if __name__ == "__main__":
    unittest.main()
