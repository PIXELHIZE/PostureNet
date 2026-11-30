"""Audit the source-number groups in the Don't Be a Turtle photo manifest."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image


def audit(manifest: Path) -> dict:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    fingerprints = []
    files_with_exif = 0
    exact = defaultdict(list)
    for row in rows:
        with Image.open(manifest.parent / row['path']) as original:
            image = original.convert('RGB')
        gray = np.asarray(image.convert('L').resize((9, 8)), dtype=np.int16)
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
        difference_hash = sum(int(bit) << index for index, bit in enumerate(bits))
        thumbnail = np.asarray(image.resize((16, 16)), dtype=np.float32)
        fingerprints.append((difference_hash, thumbnail))
        files_with_exif += bool(image.getexif())
        exact[row['sha256']].append(row['sourceFileName'])

    near = []
    crossing = []
    for index, (right_hash, right_thumbnail) in enumerate(fingerprints):
        for earlier in range(index):
            left_hash, left_thumbnail = fingerprints[earlier]
            hamming = (left_hash ^ right_hash).bit_count()
            if hamming > 6:
                continue
            rmse = float(np.sqrt(np.mean((left_thumbnail - right_thumbnail) ** 2)))
            if rmse > 18:
                continue
            left, right = rows[earlier], rows[index]
            pair = {
                'a': left['sourceFileName'], 'b': right['sourceFileName'],
                'hamming64': hamming, 'rgb16Rmse': round(rmse, 3),
                'aGroup': left['group'], 'bGroup': right['group'],
                'sameLabel': left['label'] == right['label'],
            }
            near.append(pair)
            if left['group'] != right['group']:
                crossing.append(pair)

    return {
        'imageCount': len(rows),
        'filesWithExif': files_with_exif,
        'exactFileDuplicateGroups': [names for names in exact.values() if len(names) > 1],
        'nearMethod': 'dHash64 Hamming<=6 AND RGB16x16 RMSE<=18; approximate global visual similarity, not identities',
        'nearPairs': len(near),
        'crossPrefixPairs': len(crossing),
        'crossPairs': crossing,
        'allPairs': near,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f"{result['imageCount']} photos, {result['nearPairs']} near pairs, "
          f"{result['crossPrefixPairs']} pairs crossing source groups.")


if __name__ == '__main__':
    main()
