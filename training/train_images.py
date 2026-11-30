#!/usr/bin/env python3
"""Train a real binary static-image posture MLP from extracted public-image features."""

import argparse
import copy
import hashlib
import json
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from support.image_dataset import FEATURE_NAMES, IMAGE_LABELS, MODEL_VIEWS, load_image_features, split_image_groups
from support.metrics import classification_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="JSONL: id,group,label,view,features[12]")
    parser.add_argument("--view", choices=MODEL_VIEWS, default="front", help="front or mirror-normalized pooled profile; never combine front/profile feature meanings")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--group-description", default="curated source groups; subject and scene identities are not established")
    parser.add_argument("--dataset-description", default="user-supplied static image features; see source manifest")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("epochs, batch-size and finite learning-rate must be positive")
    args.output = args.output or Path(__file__).resolve().parents[1] / "public/models/custom-static" / args.view
    try:
        rows, excluded = load_image_features(args.data, args.view)
        splits = split_image_groups(rows, args.seed)
    except ValueError as error:
        parser.error(str(error))
    import numpy as np
    import onnxruntime as ort
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    tensors = {key: (torch.tensor([row["features"] for row in records], dtype=torch.float32),
                     torch.tensor([IMAGE_LABELS.index(row["label"]) for row in records], dtype=torch.long))
               for key, records in splits.items() if records}
    train_x, train_y = tensors["train"]
    feature_mask = torch.ones(12)
    if args.view == "profile":
        feature_mask[8] = 0  # The signed nose direction must not become a label shortcut.
    mean = (train_x * feature_mask).mean(0)
    std = (train_x * feature_mask).std(0, unbiased=False).clamp(min=1e-5)

    class StaticPostureMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("feature_mean", mean)
            self.register_buffer("feature_std", std)
            self.register_buffer("feature_mask", feature_mask)
            self.network = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Dropout(.1),
                                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, features):
            normalized = ((features * self.feature_mask - self.feature_mean) / self.feature_std).clamp(-10, 10)
            return self.network(normalized)

    model = StaticPostureMLP()
    counts = torch.bincount(train_y, minlength=2).float()
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    def evaluate(key):
        features, labels = tensors[key]
        model.eval()
        with torch.no_grad():
            logits = model(features)
            loss = criterion(logits, labels).item()
            probabilities = torch.softmax(logits, -1).tolist()
        metrics = classification_metrics(labels.tolist(), logits.argmax(-1).tolist(), IMAGE_LABELS)
        metrics["loss"] = loss
        return metrics, probabilities

    initial_state = copy.deepcopy(model.state_dict())
    before, before_probabilities = evaluate("test")
    history = [{"epoch": 0, "trainLoss": evaluate("train")[0]["loss"],
                "validationLoss": evaluate("validation")[0]["loss"] if "validation" in tensors else None}]
    best, best_loss, selected_epoch = None, float("inf"), args.epochs
    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
        train_loss = evaluate("train")[0]["loss"]
        validation_loss = evaluate("validation")[0]["loss"] if "validation" in tensors else None
        history.append({"epoch": epoch, "trainLoss": train_loss, "validationLoss": validation_loss})
        if validation_loss is not None and validation_loss < best_loss:
            best_loss, best, selected_epoch = validation_loss, copy.deepcopy(model.state_dict()), epoch
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} train_loss={train_loss:.5f}" + (f" validation_loss={validation_loss:.5f}" if validation_loss is not None else ""))
    if best is not None:
        model.load_state_dict(best)
    after, after_probabilities = evaluate("test")
    trained_state = copy.deepcopy(model.state_dict())
    created = datetime.now(timezone.utc).isoformat()
    test_predictions = [{"id": row["id"], "group": row["group"], "view": row["view"], "actual": row["label"],
                         "beforeProbabilities": before_probability, "afterProbabilities": after_probability,
                         "beforePrediction": IMAGE_LABELS[max(range(2), key=lambda index: before_probability[index])],
                         "afterPrediction": IMAGE_LABELS[max(range(2), key=lambda index: after_probability[index])]}
                        for row, before_probability, after_probability in zip(splits["test"], before_probabilities, after_probabilities)]
    metadata = {
        "schemaVersion": 1, "modelType": "static-mlp", "trained": True, "view": args.view,
        "featureNames": FEATURE_NAMES, "labels": IMAGE_LABELS, "inputName": "features", "outputName": "logits",
        "inputShape": [None, 12], "inputTransform": "raw-features-normalization-embedded",
        "featureMean": mean.tolist(), "featureStd": std.tolist(), "normalizedClamp": [-10, 10],
        "featureMask": feature_mask.tolist(), "droppedFeatureIndices": [8] if args.view == "profile" else [],
        "modelFile": "posture-static.onnx", "initialModelFile": "posture-static-initial.onnx",
        "createdAt": created, "selectedEpoch": selected_epoch,
        "architecture": {"name": "StaticPostureMLP", "hiddenSizes": [32, 16], "dropout": .1,
                         "parameters": sum(parameter.numel() for parameter in model.parameters())},
    }
    report = {
        "schemaVersion": 1, "createdAt": created, "modelType": "static-mlp", "view": args.view,
        "sourceFeatureFile": str(args.data.resolve()), "sourceFeatureSha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "datasetDescription": args.dataset_description,
        "seed": args.seed, "epochs": args.epochs, "selectedEpoch": selected_epoch,
        "selection": "lowest validation loss" if best is not None else "fixed epochs; no validation split",
        "groupDescription": args.group_description,
        "splitMethod": "deterministic label-balanced disjoint groups; labels only, never model scores, select the split",
        "groups": {key: sorted({row["group"] for row in records}) for key, records in splits.items()},
        "ids": {key: [row["id"] for row in records] for key, records in splits.items()},
        "counts": {key: {label: sum(row["label"] == label for row in records) for label in IMAGE_LABELS} for key, records in splits.items()},
        "excluded": excluded, "before": before, "after": after,
        "train": evaluate("train")[0],
        "validation": evaluate("validation")[0] if "validation" in tensors else None,
        "comparison": "same randomly initialized MLP vs trained MLP, identical held-out images; not MediaPipe pretraining comparison",
        "delta": {name: after[name] - before[name] for name in ("accuracy", "macroF1")},
        "history": history, "labels": IMAGE_LABELS, "onnxRuntimeVerified": True,
        "configuration": {"learningRate": args.learning_rate, "batchSize": args.batch_size, "device": "cpu",
                          "torchVersion": torch.__version__, "deterministicAlgorithms": True},
        "caveats": ["The MLP classifies still photos independently.",
                    "Sleep/down is excluded and is not represented by the binary model.",
                    "Dataset pose labels are not a clinical diagnosis.",
                    "Held-out source groups do not imply webcam or new-person accuracy unless group identities establish that independence.",
                    "No test metric selects epochs. Repeated tuning on test results would invalidate the held-out comparison.",
                    "Static image F1 does not validate the app's 15-second reminder behavior."],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".static-", dir=args.output) as temporary:
        staging = Path(temporary)
        sample = tensors["test"][0][:min(8, len(splits["test"]))]
        for filename, state in ((metadata["initialModelFile"], initial_state), (metadata["modelFile"], trained_state)):
            model.load_state_dict(state)
            model.eval()
            torch.onnx.export(model, torch.zeros(1, 12), str(staging / filename), input_names=["features"], output_names=["logits"],
                              dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
            session = ort.InferenceSession(str(staging / filename), providers=["CPUExecutionProvider"])
            with torch.no_grad():
                expected = model(sample).numpy()
            actual = session.run(["logits"], {"features": sample.numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        model.load_state_dict(trained_state)
        torch.save({"state_dict": trained_state, "initial_state_dict": initial_state, "metadata": metadata}, staging / "posture-static.pt")
        for filename, value in (("model.json", metadata), ("training-report.json", report),
                                ("loss-history.json", history), ("test-predictions.json", test_predictions)):
            (staging / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            if path.name != "model.json":
                path.replace(args.output / path.name)
        (staging / "model.json").replace(args.output / "model.json")
    print(json.dumps({"before": before, "after": after, "delta": report["delta"], "groups": report["groups"], "output": str(args.output.resolve())}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
