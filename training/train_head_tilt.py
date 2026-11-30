"""Train and verify two small supervised head-down classifiers on Pointing'04."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from support.metrics import classification_metrics


FEATURES = {
    'face': ['pitch', 'absYaw', 'absRoll', 'foreheadHeight', 'noseHeight', 'mouthHeight', 'chinHeight',
             'noseOffset', 'noseDepth', 'chinDepth'],
    'pose': ['noseHeight', 'noseOffset', 'noseDepth', 'earHeight', 'earOffset', 'earDepth', 'sideLength',
             'farEyeSpan', 'hasFarEye'],
}
LABELS = ['other', 'down']
SOURCE = 'https://doi.org/10.6084/m9.figshare.5142466.v2'
SEED = 42


class HeadTiltMLP(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer('mean', values.mean(0))
        self.register_buffer('std', values.std(0, unbiased=False).clamp(min=1e-5))
        self.layers = nn.Sequential(nn.Linear(values.shape[1], 24), nn.ReLU(), nn.Dropout(.1),
                                    nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 2))

    def forward(self, features):
        return self.layers(((features - self.mean) / self.std).clamp(-10, 10))


def metrics(rows, scores, cutoff):
    labels = [int(row['verticalAngle'] <= -30) for row in rows]
    predictions = [int(score >= cutoff) for score in scores]
    result = classification_metrics(labels, predictions, LABELS)
    diagonal = [index for index, row in enumerate(rows)
                if row['verticalAngle'] <= -30 and abs(row['horizontalAngle']) >= 30]
    detected = sum(predictions[index] for index in diagonal)
    result['diagonalDown'] = {'total': len(diagonal), 'detected': detected}
    return result


def train(kind, datasets, epochs, output):
    feature_names = FEATURES[kind]
    torch.manual_seed(SEED)
    rows = {split: [row for row in records if row[kind] is not None] for split, records in datasets.items()}
    if any(len(records) < 2 for records in rows.values()):
        raise ValueError(f'{kind} requires nonempty training, validation and test splits')
    if any(len(row[kind]) != len(feature_names) or not np.isfinite(row[kind]).all()
           for records in rows.values() for row in records):
        raise ValueError(f'Invalid {kind} features')
    x = {split: torch.tensor([row[kind] for row in records], dtype=torch.float32) for split, records in rows.items()}
    y = {split: torch.tensor([int(row['verticalAngle'] <= -30) for row in records], dtype=torch.long)
         for split, records in rows.items()}
    counts = torch.bincount(y['train'], minlength=2)
    if (counts == 0).any():
        raise ValueError(f'{kind} training split needs both categories')
    model = HeadTiltMLP(x['train'])
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (counts * 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    loader = DataLoader(TensorDataset(x['train'], y['train']), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        logits = model(x[split])
        return loss_fn(logits, y[split]).item(), logits.softmax(dim=1)[:, 1].tolist()

    _, initial_scores = evaluate('test')
    best_loss, best_epoch, best = float('inf'), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, labels in loader:
            optimizer.zero_grad()
            loss_fn(model(inputs), labels).backward()
            optimizer.step()
        train_loss = evaluate('train')[0]
        validation_loss = evaluate('validation')[0]
        history.append({'epoch': epoch, 'trainLoss': train_loss, 'validationLoss': validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch, best = validation_loss, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    _, validation_scores = evaluate('validation')

    def threshold_quality(cutoff):
        precision_recall = metrics(rows['validation'], validation_scores, cutoff)['perClass']['down']
        precision, recall = precision_recall['precision'], precision_recall['recall']
        # Prefer precision when an extra head-down decision can override another model.
        return 1.25 * precision * recall / max(.25 * precision + recall, 1e-10), cutoff

    cutoff = max((step / 100 for step in range(60, 96)), key=threshold_quality)
    _, test_scores = evaluate('test')
    directory = output / kind
    directory.mkdir(parents=True, exist_ok=True)
    model_file = 'head-tilt.onnx'
    onnx_path = directory / model_file
    torch.onnx.export(model, x['test'][:1], str(onnx_path), input_names=['features'], output_names=['logits'],
                      dynamic_axes={'features': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17, dynamo=False)
    runtime = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    with torch.no_grad():
        expected = model(x['test']).numpy()
    np.testing.assert_allclose(runtime.run(['logits'], {'features': x['test'].numpy()})[0], expected, rtol=1e-4, atol=1e-5)
    metadata = {'schemaVersion': 1, 'modelType': 'head-tilt-mlp', 'inputKind': kind, 'featureNames': feature_names,
                'labels': LABELS, 'modelFile': model_file, 'downCutoff': cutoff, 'selectedEpoch': best_epoch,
                'source': SOURCE, 'trained': True}
    (directory / 'model.json').write_text(json.dumps(metadata, indent=2) + '\n')
    torch.save(best, directory / 'head-tilt.pt')
    return {
        'counts': {split: len(records) for split, records in rows.items()},
        'selectedEpoch': best_epoch, 'history': history, 'cutoff': cutoff,
        'before': metrics(rows['test'], initial_scores, .5), 'after': metrics(rows['test'], test_scores, cutoff),
        'validation': metrics(rows['validation'], validation_scores, cutoff),
        'testScores': [{'id': row['id'], 'downScore': score, 'diagonal': abs(row['horizontalAngle']) >= 30}
                       for row, score in zip(rows['test'], test_scores)],
        'onnxRuntimeVerified': True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=90)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    data = args.features.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    group_names = sorted({row['group'] for row in rows})
    if len(rows) != 2790 or len(group_names) != 15 or len({row['id'] for row in rows}) != 2790:
        raise ValueError('Expected 2,790 Pointing04 photos across 15 distinct people')
    random.Random(SEED).shuffle(group_names)
    groups = {'train': group_names[:9], 'validation': group_names[9:12], 'test': group_names[12:]}
    datasets = {split: [row for row in rows if row['group'] in selected] for split, selected in groups.items()}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {kind: train(kind, datasets, args.epochs, args.output) for kind in FEATURES}
    scores = {kind: {row['id']: row['downScore'] for row in result['testScores']} for kind, result in results.items()}
    recognized, detected = set(), set()
    for row in datasets['test']:
        kind = 'face' if row['id'] in scores['face'] else 'pose'
        score = scores[kind].get(row['id'])
        if score is not None:
            recognized.add(row['id'])
            if score >= results[kind]['cutoff']:
                detected.add(row['id'])
    down = {row['id'] for row in datasets['test'] if row['verticalAngle'] <= -30}
    diagonal = {row['id'] for row in datasets['test'] if row['id'] in down and abs(row['horizontalAngle']) >= 30}
    routed = {'photos': len(datasets['test']), 'withFeatures': len(recognized), 'downTotal': len(down),
              'downDetected': len(down & detected), 'otherFalseDown': len(detected - down),
              'diagonalDownTotal': len(diagonal), 'diagonalDownDetected': len(diagonal & detected)}
    report = {'source': SOURCE, 'photos': len(rows), 'groups': groups, 'seed': SEED, 'epochs': args.epochs,
              'target': 'Nominal vertical angle <= -30 degrees from source filenames',
              'diagonal': 'Down and abs(horizontal angle) >= 30 degrees',
              'scope': 'Controlled still-photo head pitch, not forward head translation, duration, or webcam accuracy',
              'featureFileSha256': hashlib.sha256(data).hexdigest(), 'models': results, 'routedTest': routed}
    (args.output / 'training-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for kind, value in results.items():
        print(kind, 'samples:', value['counts'], 'cutoff:', value['cutoff'],
              'test F1:', value['after']['macroF1'], 'diagonal:', value['after']['diagonalDown'])
    print('Routed face-first test:', routed)


if __name__ == '__main__':
    main()
