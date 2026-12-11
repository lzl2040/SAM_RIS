import ast
import copy
import json
from contextlib import nullcontext
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.utils.data import ConcatDataset, Dataset


ROOT = Path(__file__).resolve().parents[1]


def load_definitions(path, names, namespace):
    """Load real definitions without importing GPU/data/visualization dependencies."""
    tree = ast.parse((ROOT / path).read_text())
    nodes = [copy.deepcopy(node) for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)
    return namespace


class Tokenized(SimpleNamespace):
    def to(self, device):
        return self


class Bert(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 768)
        self.calls = 0

    def forward(self, input_ids, query_embeds, **kwargs):
        self.calls += 1
        text = self.embedding(input_ids)
        query = query_embeds + text.mean(dim=1, keepdim=True)
        if "encoder_hidden_states" in kwargs:
            query = query + kwargs["encoder_hidden_states"].mean(dim=1, keepdim=True)
        text = text + query.mean(dim=1, keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.cat([query, text], dim=1))


def qformer_class():
    namespace = load_definitions(
        "lavis/models/blip2_models/blip2_qformer.py", ["Blip2Qformer"],
        {"Blip2Base": nn.Module, "registry": SimpleNamespace(register_model=lambda _: lambda cls: cls),
         "torch": torch, "BlipOutputFeatures": lambda **kwargs: SimpleNamespace(**kwargs)},
    )
    cls = namespace["Blip2Qformer"]
    # Keep the real feature-extraction methods; replace only heavyweight initialization.
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.visual_encoder = nn.Linear(4, 768)
    model.ln_vision = nn.Identity()
    model.Qformer = nn.Module()
    model.Qformer.bert = Bert()
    model.query_tokens = nn.Parameter(torch.randn(1, 4, 768))
    model.device = "cpu"
    model.maybe_autocast = lambda: torch.autocast("cpu", enabled=False)
    model.tokenizer = lambda *args, **kwargs: Tokenized(
        input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.long))
    return model


class ControlledAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.parser = runpy.run_path(str(ROOT / "args.py"))["get_parser"]()

    def test_benchmark_flags_do_not_leak_into_training_parser(self):
        parse = runpy.run_path(str(ROOT / "benchmark_validation.py"))["benchmark_options"]
        options, remaining = parse([
            "--bench_samples", "20", "--bench_batches", "1", "4", "--bench_repeats", "2",
            "--resume", "/tmp/checkpoint.pth", "--val_amp", "--dataset", "refcoco+",
        ])
        self.assertEqual(options.bench_samples, 20)
        self.assertEqual(options.bench_batches, [1, 4])
        self.assertEqual(options.bench_repeats, 2)
        args = self.parser.parse_args(remaining)
        self.assertEqual(args.dataset, "refcoco+")
        self.assertTrue(args.val_amp)
        self.assertEqual(args.resume, "/tmp/checkpoint.pth")

    def model(self, mode, output="text", dataset="all", mosmed_prompt="original",
              medical_split_setting="standard"):
        qformer = qformer_class()
        sam = nn.Module()
        sam.sam_prompt_encoder = nn.Module()
        sam.sam_prompt_encoder.no_mask_embed = nn.Embedding(1, 256)
        sam.sam_mask_decoder = nn.Linear(256, 1)
        sam.image_encoder = nn.Module()
        sam.image_encoder.fusion = nn.Linear(768, 768)
        sam.image_encoder.backbone = nn.Linear(4, 4)
        namespace = load_definitions(
            "model/SAM2_RIS.py", ["FeatureResizer", "SAM2_RIS"],
            {"nn": nn, "torch": torch, "os": os, "load_blip2_qformer": lambda *args: qformer},
        )
        args = self.parser.parse_args(["--ablation", mode, "--tmfm_output", output,
                                      "--dataset", dataset, "--mosmed_prompt", mosmed_prompt,
                                      "--medical_split_setting", medical_split_setting])
        return namespace["SAM2_RIS"](sam, args, device="cpu")

    def test_medical_split_setting_is_checkpointed_and_legacy_means_standard(self):
        namespace = load_definitions(
            "train_with_val.py", ["make_checkpoint", "check_checkpoint_config"], {"torch": torch})
        check = namespace["check_checkpoint_config"]
        for dataset in ("qata", "mosmed"):
            model = self.model("full", dataset=dataset, medical_split_setting="trainval_test")
            state = Mock(state_dict=lambda: {})
            checkpoint, _ = namespace["make_checkpoint"](model, state, state, state, 0, .5, 1.)
            self.assertEqual(checkpoint["experiment_config"]["medical_split_setting"], "trainval_test")
            standard = SimpleNamespace(
                experiment_config=dict(model.experiment_config, medical_split_setting="standard"))
            legacy = {"experiment_config": {
                key: value for key, value in standard.experiment_config.items()
                if key != "medical_split_setting"
            }}
            for inference in (False, True):
                check(checkpoint, model, inference=inference)
                check(legacy, standard, inference=inference)
                for saved, current in ((legacy, model), (checkpoint, standard)):
                    with self.assertRaisesRegex(ValueError, "medical_split_setting"):
                        check(saved, current, inference=inference)
            self.assertNotIn("medical_split_setting", legacy["experiment_config"])

    def test_standalone_medical_evaluation_checks_split_setting_and_labels_nonindependent_results(self):
        tree = ast.parse((ROOT / "test.py").read_text())
        guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                     and "saved_setting =" in ast.unparse(node)
                     and ast.unparse(node.test) == "args.dataset in ('qata', 'mosmed')")
        for saved_setting in (None, "standard", "trainval_test"):
            for current in ("standard", "trainval_test"):
                namespace = {
                    "args": SimpleNamespace(dataset="mosmed", medical_split_setting=current),
                    "saved_config": (None if saved_setting is None
                                     else {"medical_split_setting": saved_setting}),
                    "logger": Mock(),
                }
                code = compile(ast.Module(body=[guard], type_ignores=[]), "test.py", "exec")
                if (saved_setting or "standard") != current:
                    with self.assertRaisesRegex(ValueError, "medical_split_setting"):
                        exec(code, namespace)
                else:
                    exec(code, namespace)
                    self.assertEqual(namespace["logger"].warning.called, current == "trainval_test")

    def test_trainval_validation_loads_test_and_rejects_incompatible_training_options(self):
        namespace = load_definitions(
            "train_with_val.py", ["build_refcoco_val_loader"],
            {"get_dataset": Mock(return_value=[]), "torch": torch,
             "DataLoader": lambda dataset, **kwargs: dataset},
        )
        for name in ("qata", "mosmed"):
            for setting, split in (("standard", "val"), ("trainval_test", "test")):
                args = self.parser.parse_args(["--dataset", name, "--medical_split_setting", setting])
                namespace["build_refcoco_val_loader"](args, None, None)
                self.assertEqual(namespace["get_dataset"].call_args.args, (split,))
                self.assertTrue(namespace["get_dataset"].call_args.kwargs["eval_mode"])
                self.assertEqual(args.dataset, name)
        tree = ast.parse((ROOT / "train_with_val.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        guard = next(node for node in main.body if isinstance(node, ast.If)
                     and ast.unparse(node.test) == "args.medical_split_setting == 'trainval_test'")
        for options, valid in (
            (["--dataset", "mosmed"], True),
            (["--dataset", "qata", "--val_dataset", "qata"], True),
            (["--dataset", "mosmed", "--val_interval", "0", "--medical_test_only"], True),
            (["--dataset", "all"], False),
            (["--dataset", "mosmed", "--val_dataset", "qata"], False),
            (["--dataset", "mosmed", "--val_interval", "0"], False),
        ):
            args = self.parser.parse_args(["--medical_split_setting", "trainval_test", *options])
            parser = SimpleNamespace(error=Mock(side_effect=ValueError("Invalid setting")))
            code = compile(ast.Module(body=[guard], type_ignores=[]), "train_with_val.py", "exec")
            if valid:
                exec(code, {"args": args, "parser": parser})
            else:
                with self.assertRaisesRegex(ValueError, "Invalid setting"):
                    exec(code, {"args": args, "parser": parser})

    def test_four_modes_freeze_qformer_but_train_projection_and_active_fusion(self):
        for mode, mma, tmfm in [
            ("baseline", False, False), ("mma_only", True, False),
            ("tmfm_only", False, True), ("full", True, True),
        ]:
            with self.subTest(mode=mode):
                model = self.model(mode)
                model.train()
                frozen_before = {key: value.detach().clone()
                                 for key, value in model.blip2_qformer.state_dict().items()}
                projection_before = model.query_resizer.fc.weight.detach().clone()
                fusion_before = model.sam2_model.image_encoder.fusion.weight.detach().clone()
                optimizer = torch.optim.AdamW(
                    [parameter for parameter in model.parameters() if parameter.requires_grad], lr=2e-4)
                query, prompts, features, _ = model.generate_queries(torch.randn(1, 2, 4), ["object"])
                self.assertEqual(query is not None, mma)
                self.assertEqual(model.blip2_qformer.Qformer.bert.calls, 2 if tmfm else 1)
                self.assertEqual(prompts.shape, (1, 3 if tmfm else 4, 256))
                self.assertEqual(model.sam2_model.image_encoder.fusion.weight.requires_grad, mma)
                self.assertFalse(model.sam2_model.image_encoder.backbone.weight.requires_grad)
                self.assertTrue(model.blip2_qformer.Qformer.training)
                self.assertFalse(features.requires_grad)
                loss = prompts[..., 0].square().mean()
                if mma:
                    self.assertFalse(query.requires_grad)
                    loss = loss + model.sam2_model.image_encoder.fusion(query).square().mean()
                loss.backward()
                self.assertGreater(model.query_resizer.fc.weight.grad.abs().sum().item(), 0)
                for parameter in model.blip2_qformer.parameters():
                    self.assertFalse(parameter.requires_grad)
                    self.assertIsNone(parameter.grad)
                optimizer.step()
                for key, value in model.blip2_qformer.state_dict().items():
                    torch.testing.assert_close(value, frozen_before[key], rtol=0, atol=0)
                self.assertFalse(torch.equal(projection_before, model.query_resizer.fc.weight))
                self.assertEqual(torch.equal(fusion_before, model.sam2_model.image_encoder.fusion.weight), not mma)
                with torch.no_grad():
                    self.assertFalse(model.generate_queries(torch.randn(1, 2, 4), ["object"])[1].requires_grad)

    def test_tmfm_tokens_and_legacy_no_grad_api(self):
        for output, length in [("text", 3), ("query", 4), ("all", 7), ("cls", 1)]:
            with self.subTest(output=output):
                model = self.model("full", output)
                self.assertEqual(model.generate_queries(torch.randn(1, 2, 4), ["object"])[1].shape[1], length)
        model = qformer_class()
        result, _ = model.extract_features({"image": torch.randn(1, 2, 4), "text_input": ["object"]})
        self.assertFalse(result.multimodal_embeds.requires_grad)

    def test_checkpoint_retains_trainable_embeddings_and_rejects_wrong_mode(self):
        namespace = load_definitions(
            "train_with_val.py", ["make_checkpoint", "load_resume_checkpoint", "check_checkpoint_config"],
            {"torch": torch, "os": os, "move_optimizer_to_device": Mock()},
        )
        model = self.model("baseline")
        state = Mock(state_dict=lambda: {})
        checkpoint, saved = namespace["make_checkpoint"](model, state, state, state, 0, .5, 1.)
        self.assertIn("sam2_model.sam_prompt_encoder.no_mask_embed.weight", saved)
        self.assertEqual(checkpoint["experiment_config"]["ablation"], "baseline")
        self.assertFalse(checkpoint["experiment_config"]["qformer_grad"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            torch.save(checkpoint, path)
            restored = self.model("baseline")
            namespace["load_resume_checkpoint"](path, restored, state, state, state, "cpu", Mock())
            torch.testing.assert_close(restored.sam2_model.sam_prompt_encoder.no_mask_embed.weight,
                                       model.sam2_model.sam_prompt_encoder.no_mask_embed.weight)
            for other in [self.model("full"), self.model("mma_only")]:
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    namespace["load_resume_checkpoint"](path, other, state, state, state, "cpu", Mock())
            checkpoint["experiment_config"] = dict(model.experiment_config, qformer_grad=True)
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                namespace["load_resume_checkpoint"](path, model, state, state, state, "cpu", Mock())
            checkpoint.pop("experiment_config")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                namespace["load_resume_checkpoint"](path, model, state, state, state, "cpu", Mock())

    def test_mosmed_prompt_is_checkpointed_and_legacy_checkpoints_default_to_original(self):
        namespace = load_definitions(
            "train_with_val.py", ["make_checkpoint", "check_checkpoint_config"], {"torch": torch})
        model = self.model("full", dataset="mosmed", mosmed_prompt="generic")
        state = Mock(state_dict=lambda: {})
        checkpoint, _ = namespace["make_checkpoint"](model, state, state, state, 0, .5, 1.)
        check = namespace["check_checkpoint_config"]
        check(checkpoint, model, inference=True)
        legacy = {"experiment_config": {
            key: value for key, value in model.experiment_config.items() if key != "mosmed_prompt"
        }}
        original_model = SimpleNamespace(
            experiment_config=dict(model.experiment_config, mosmed_prompt="original"))
        for inference in (False, True):
            check(legacy, original_model, inference=inference)
            for saved, current in ((legacy, model), (checkpoint, original_model)):
                with self.assertRaisesRegex(ValueError, "mosmed_prompt"):
                    check(saved, current, inference=inference)
        self.assertNotIn("mosmed_prompt", legacy["experiment_config"])

    def test_standalone_medical_test_rejects_prompt_mismatch(self):
        tree = ast.parse((ROOT / "test.py").read_text())
        guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                     and "mosmed_prompt" in ast.unparse(node.test))
        for saved_mode, current_mode in ((None, "original"), (None, "generic"),
                                         ("generic", "original"), ("generic", "generic")):
            namespace = {
                "args": SimpleNamespace(dataset="mosmed", mosmed_prompt=current_mode),
                "saved_config": None if saved_mode is None else {"mosmed_prompt": saved_mode},
            }
            code = compile(ast.Module(body=[guard], type_ignores=[]), "test.py", "exec")
            if (saved_mode or "original") == current_mode:
                exec(code, namespace)
            else:
                with self.assertRaisesRegex(ValueError, "mosmed_prompt"):
                    exec(code, namespace)

    def test_mixed_filter_removes_cross_dataset_overlap_and_updates_lengths(self):
        class ReferDataset(Dataset):
            def __init__(self, args, **kwargs):
                ids = {"refcoco": [1, 2], "refcoco+": [2, 3], "refcocog": [3, 4]}[args.dataset]
                self.refer = SimpleNamespace(Refs={
                    1: {"image_id": ids[0], "split": "train"},
                    2: {"image_id": ids[1], "split": "train"},
                    3: {"image_id": 1 if args.dataset == "refcocog" else 9, "split": "val"},
                })
                self.ref_ids = [1, 2]
                self.captions = [[str(value)] for value in ids]

            def __len__(self):
                return len(self.ref_ids)

        namespace = load_definitions("train_with_val.py", ["get_dataset"], {"ConcatDataset": ConcatDataset})
        args = self.parser.parse_args(["--exclude_eval_images"])
        with patch.dict("sys.modules", {"data.dataset_refer_bert": SimpleNamespace(ReferDataset=ReferDataset)}):
            dataset = namespace["get_dataset"]("train", None, None, args)
        self.assertEqual(len(dataset), 5)
        self.assertEqual(dataset.datasets[0].ref_ids, [2])
        self.assertEqual(dataset.datasets[0].captions, [["2"]])
        self.assertEqual(args.dataset, "all")

    def test_validation_follows_single_dataset_and_restores_args(self):
        args = self.parser.parse_args(["--dataset", "refcocog", "--splitBy", "umd"])
        captured = []

        def get_dataset(*unused, **kwargs):
            captured.append((kwargs["args"].dataset, kwargs["args"].splitBy))
            return []

        namespace = load_definitions(
            "train_with_val.py", ["build_refcoco_val_loader"],
            {"get_dataset": get_dataset, "torch": torch, "DataLoader": lambda **kwargs: kwargs},
        )
        # DataLoader receives the dataset as its first positional argument.
        namespace["DataLoader"] = lambda dataset, **kwargs: dataset
        namespace["build_refcoco_val_loader"](args, None, None)
        self.assertEqual(captured, [("refcocog", "umd")])
        self.assertEqual((args.dataset, args.splitBy), ("refcocog", "umd"))
        namespace["get_dataset"] = Mock(side_effect=RuntimeError("missing dataset"))
        with self.assertRaises(RuntimeError):
            namespace["build_refcoco_val_loader"](args, None, None)
        self.assertEqual((args.dataset, args.splitBy), ("refcocog", "umd"))

    def test_controlled_visuals_need_no_previous_caption_and_save_probability(self):
        import numpy as np
        from PIL import Image

        tree = ast.parse((ROOT / "test.py").read_text())
        node = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "args.controlled_visuals"
                    and any(isinstance(child, ast.Name) and child.id == "probabilities"
                            for child in ast.walk(node)))
        with tempfile.TemporaryDirectory() as directory:
            namespace = {
                "args": SimpleNamespace(controlled_visuals=True),
                "Image": Image, "np": np, "os": os, "img_save_path": directory,
                "probabilities": np.array([[[[.25, .75]]]]),
                "sam2_pred": np.array([[[0, 1]]], dtype=np.uint8),
                "obj_cap": "the object", "this_iou": .5,
            }
            exec(compile(ast.Module(body=[node], type_ignores=[]), "test.py", "exec"), namespace)
            self.assertEqual(np.array(Image.open(Path(directory) / "probability.png")).ravel().tolist(), [63, 191])
            self.assertEqual(np.array(Image.open(Path(directory) / "mask.png")).ravel().tolist(), [0, 255])
            self.assertIn("IoU:0.5", (Path(directory) / "caption.txt").read_text())

    def test_batched_validation_preserves_all_caption_metrics(self):
        namespace = load_definitions(
            "train_with_val.py", ["validate_refcoco", "local_print_step"],
            {"torch": torch, "F": torch.nn.functional, "nullcontext": nullcontext,
             "tqdm": lambda iterable: iterable},
        )

        class Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.seen = []

            def forward(self, image, cnn, raw, blip, target, captions, *args, **kwargs):
                self.calls += 1
                self.seen.extend(captions)
                self_grad = torch.is_grad_enabled()
                assert not self_grad
                assert image.shape[0] == len(captions)
                masks = {
                    "perfect": [[1., -1.], [-1., -1.]],
                    "wrong": [[-1., 1.], [-1., -1.]],
                    "full": [[1., 1.], [1., 1.]],
                    "empty": [[-1., -1.], [-1., -1.]],
                }
                logits = torch.tensor([masks[caption] for caption in captions])[:, None]
                return None, logits, None, None, None

        image = torch.zeros(1, 3, 2, 2)
        target = torch.tensor([[[1, 0], [0, 0]]])
        row = (image, image, target, ["perfect#####wrong#####full#####empty#####perfect"],
               image, image, {"org_size": torch.tensor([[2, 2]]), "raw_masks": target})
        results = []
        for batch_size in (1, 2, 4):
            model = Predictor()
            metrics = namespace["validate_refcoco"](
                model, [row], "cpu", Mock(), 0, 1, batch_size=batch_size)
            self.assertTrue(model.training)
            self.assertEqual(len(model.seen), 5)
            self.assertEqual(model.calls, (5 + batch_size - 1) // batch_size)
            self.assertAlmostEqual(metrics["mIoU"], .45)
            self.assertAlmostEqual(metrics["oIoU"], 3 / 9)
            self.assertEqual(metrics["Precision@0.5"], 40.)
            results.append(metrics)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        row = (image, image, torch.zeros_like(target), ["empty"], image, image,
               {"org_size": torch.tensor([[2, 2]]), "raw_masks": torch.zeros_like(target)})
        model = Predictor().eval()
        metrics = namespace["validate_refcoco"](model, [row], "cpu", Mock(), 0, 0)
        self.assertFalse(model.training)
        self.assertEqual(metrics["mIoU"], 0.)
        self.assertEqual(metrics["oIoU"], 0.)

        metrics = namespace["validate_refcoco"](
            model, [row], "cpu", Mock(), 0, 0, report_dice=True, split_name="Test")
        self.assertEqual(metrics["Dice"], 0.)
        row = (image, image, target, ["perfect#####full"], image, image,
               {"org_size": torch.tensor([[2, 2]]), "raw_masks": target})
        logger = Mock()
        metrics = namespace["validate_refcoco"](
            model, [row], "cpu", logger, 9, 1, report_dice=True, split_name="Test")
        expected_dice = (2 / (2 + 1e-5) + 2 / (5 + 1e-5)) / 2
        self.assertAlmostEqual(metrics["Dice"], expected_dice)
        self.assertIn("Test Final Epoch: 10", logger.info.call_args.args[0])
        self.assertIn("Dice:", logger.info.call_args.args[0])

    def test_medical_test_loads_validation_best_and_saves_test_metrics(self):
        evaluate = Mock(return_value={"mIoU": .4, "oIoU": .6, "Dice": .5})
        get_dataset = Mock(return_value=[1, 2])
        namespace = load_definitions(
            "train_with_val.py", ["test_best_medical_checkpoint", "check_checkpoint_config"],
            {"torch": torch, "Path": Path, "json": json, "get_dataset": get_dataset,
             "DataLoader": lambda dataset, **kwargs: dataset, "validate_refcoco": evaluate})
        model = nn.Linear(1, 1)
        model.experiment_config = {"ablation": "full", "world_size": 1, "batch_size": 36,
                                   "image_size": 480, "dataset": "qata"}
        args = SimpleNamespace(dataset="qata", workers=0, val_print_interval=0,
                               val_batch_size=4, val_amp=False)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "ris_sam_model_best_oiou.pth"
            checkpoint = {
                "model": {"weight": torch.tensor([[.25]]), "bias": torch.tensor([.1])},
                "epoch": 10,
                "experiment_config": dict(model.experiment_config, world_size=8, batch_size=12),
            }
            torch.save(checkpoint, checkpoint_path)
            result = namespace["test_best_medical_checkpoint"](
                model, args, None, None, "cpu", Mock(), directory)
            self.assertAlmostEqual(model.weight.item(), .25)
            self.assertEqual(get_dataset.call_args.args, ("test",))
            self.assertTrue(get_dataset.call_args.kwargs["eval_mode"])
            self.assertEqual(evaluate.call_args.args[4], 9)
            self.assertTrue(evaluate.call_args.kwargs["report_dice"])
            self.assertEqual(evaluate.call_args.kwargs["split_name"], "Test")
            saved = json.loads((Path(directory) / "medical_test_results.json").read_text())
            self.assertEqual(saved["metrics"], result)
            self.assertTrue(saved["independent_test"])
            self.assertEqual(saved["train_splits"], ["train"])
            self.assertEqual(saved["epoch"], 10)
            self.assertEqual(saved["split"], "test")
            with self.assertRaisesRegex(ValueError, "batch_size.*checkpoint=12, current=36"):
                namespace["check_checkpoint_config"](checkpoint, model)
            for key, wrong in [("ablation", "baseline"), ("image_size", 1024), ("dataset", "mosmed")]:
                incompatible = copy.deepcopy(checkpoint)
                incompatible["experiment_config"][key] = wrong
                torch.save(incompatible, checkpoint_path)
                with self.assertRaisesRegex(ValueError, key):
                    namespace["test_best_medical_checkpoint"](
                        model, args, None, None, "cpu", Mock(), directory)
            checkpoint_path.unlink()
            with self.assertRaises(FileNotFoundError):
                namespace["test_best_medical_checkpoint"](
                    model, args, None, None, "cpu", Mock(), directory)

    def test_test_as_validation_results_are_not_saved_as_independent_test(self):
        evaluate = Mock(return_value={"mIoU": .4, "oIoU": .6, "Dice": .5})
        namespace = load_definitions(
            "train_with_val.py", ["test_best_medical_checkpoint", "check_checkpoint_config"],
            {"torch": torch, "Path": Path, "json": json, "get_dataset": Mock(return_value=[1, 2]),
             "DataLoader": lambda dataset, **kwargs: dataset, "validate_refcoco": evaluate})
        model = nn.Linear(1, 1)
        model.experiment_config = {
            "dataset": "mosmed", "medical_split_setting": "trainval_test", "mosmed_prompt": "original"}
        args = SimpleNamespace(
            dataset="mosmed", medical_split_setting="trainval_test", mosmed_prompt="original",
            workers=0, val_print_interval=0, val_batch_size=4, val_amp=False)
        with tempfile.TemporaryDirectory() as directory:
            torch.save({
                "model": model.state_dict(), "epoch": 3, "experiment_config": model.experiment_config,
            }, Path(directory) / "ris_sam_model_best_oiou.pth")
            result = namespace["test_best_medical_checkpoint"](
                model, args, None, None, "cpu", Mock(), directory)
            saved = json.loads((Path(directory) / "medical_validation_results.json").read_text())
            self.assertFalse((Path(directory) / "medical_test_results.json").exists())
            self.assertFalse(saved["independent_test"])
            self.assertEqual(saved["evaluation_role"], "model_selection_validation")
            self.assertEqual(saved["medical_split_setting"], "trainval_test")
            self.assertEqual(saved["train_splits"], ["train", "val"])
            self.assertEqual(saved["validation_split"], "test")
            self.assertEqual(saved["metrics"], result)
            self.assertIn("non-independent", evaluate.call_args.kwargs["split_name"])

    def test_medical_inference_ignores_unused_split_by_but_training_remains_strict(self):
        namespace = load_definitions(
            "train_with_val.py", ["check_checkpoint_config"], {})
        check = namespace["check_checkpoint_config"]
        for dataset in ("qata", "mosmed", "refcocog"):
            model = SimpleNamespace(experiment_config={"dataset": dataset, "splitBy": "unc"})
            checkpoint = {"experiment_config": {"dataset": dataset, "splitBy": "umd"}}
            if dataset in ("qata", "mosmed"):
                check(checkpoint, model, inference=True)
            else:
                with self.assertRaisesRegex(ValueError, "splitBy"):
                    check(checkpoint, model, inference=True)
            with self.assertRaisesRegex(ValueError, "splitBy"):
                check(checkpoint, model)

    def test_test_only_does_not_restore_training_state(self):
        tree = ast.parse((ROOT / "train_with_val.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        resume_branch = next(
            node for node in main.body if isinstance(node, ast.If)
            and ast.unparse(node.test) == "args.resume is not None")
        for test_only in (True, False):
            restore = Mock(return_value=(40, .7, .2))
            namespace = {
                "args": SimpleNamespace(resume="/run/latest.pth", medical_test_only=test_only),
                "load_resume_checkpoint": restore, "Path": Path, "model_without_ddp": Mock(),
                "optimizer": Mock(), "lr_scheduler": Mock(), "scaler": Mock(),
                "device": "cpu", "logger": Mock(),
            }
            exec(compile(ast.Module(body=[resume_branch], type_ignores=[]),
                         "train_with_val.py", "exec"), namespace)
            self.assertEqual(restore.call_count, 0 if test_only else 1)
            self.assertEqual(namespace["model_save_path"], Path("/run"))


if __name__ == "__main__":
    unittest.main()
