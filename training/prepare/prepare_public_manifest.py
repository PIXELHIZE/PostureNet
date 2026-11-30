"""Prepare the original Don't Be a Turtle training archive for feature extraction."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile


ARCHIVE_ROOT = 'dontbeturtle_train865'
ARCHIVE_SHA256 = 'd9e5b820101b22c99d8bac2a44218916431024882997a684fe85941666f38ef0'
FILENAME = re.compile(r'(front|left|right)_(normal\d*|turtle|sleep)_(\d+)\.(jpg|jpeg|png)', re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('workspace', type=Path, help='Private working folder for the original photos and local manifest')
    args = parser.parse_args()
    with args.archive.open('rb') as zip_file:
        actual_hash = hashlib.file_digest(zip_file, 'sha256').hexdigest()
    if actual_hash != ARCHIVE_SHA256:
        raise ValueError('Archive does not match the published release used in the experiment')

    args.workspace.mkdir(parents=True, exist_ok=True)
    image_dir = args.workspace / 'images'
    image_dir.mkdir(exist_ok=True)
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        annotations = json.loads(archive.read(f'{ARCHIVE_ROOT}/{ARCHIVE_ROOT}_train.json'))
        for entry in sorted(annotations['images'], key=lambda image: int(image['id'])):
            name = Path(entry['file_name']).name
            match = FILENAME.fullmatch(name)
            if match is None:
                raise ValueError(f'Unexpected image filename {name}')
            view, source_label, number, _ = match.groups()
            label = 'neutral' if source_label.startswith('normal') else 'forward' if source_label == 'turtle' else 'sleep'
            data = archive.read(f'{ARCHIVE_ROOT}/train/{name}')
            target = image_dir / name
            target.write_bytes(data)
            rows.append({
                'id': str(entry['id']), 'path': str(target.relative_to(args.workspace)),
                'label': label, 'view': view, 'group': f'source-number-prefix-{number[:2]}',
                'sourceLabel': source_label, 'sourceFileName': name,
                'sha256': hashlib.sha256(data).hexdigest(),
            })
    with (args.workspace / 'manifest.jsonl').open('w') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{len(rows)} images: {dict(Counter(row["label"] for row in rows))}')


if __name__ == '__main__':
    main()
