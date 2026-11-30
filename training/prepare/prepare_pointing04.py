"""Download the Pointing'04 pose series and read the authored angles from filenames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen


DATASET_API = 'https://api.figshare.com/v2/articles/5142466/versions/2'
ARCHIVE_NAME = re.compile(r'Person(\d{2})-([12])\.tar\.gz')
PHOTO_NAME = re.compile(r'personne(\d{2})([12])(\d{2})([+-]\d{1,2})([+-]\d{1,2})\.jpg', re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    (args.workspace / 'images').mkdir(exist_ok=True)
    with urlopen(DATASET_API, timeout=20) as response:
        dataset = json.load(response)
    series = [file for file in dataset['files'] if ARCHIVE_NAME.fullmatch(file['name'])]
    if len(series) != 30:
        raise ValueError(f'Expected 30 authored series, found {len(series)}')

    def load_series(file):
        name = file['name']
        subject, session = ARCHIVE_NAME.fullmatch(name).groups()
        saved = args.workspace / name
        content = saved.read_bytes() if saved.exists() else b''
        if hashlib.md5(content).hexdigest() != file['computed_md5']:
            with urlopen(f"https://ndownloader.figshare.com/files/{int(file['id'])}", timeout=30) as response:
                content = response.read(file['size'] + 1)
            if len(content) != file['size'] or hashlib.md5(content).hexdigest() != file['computed_md5']:
                raise ValueError(f'Archive integrity check failed: {name}')
            saved.write_bytes(content)
        rows = []
        with tarfile.open(saved, 'r:gz') as archive:
            for member in archive:
                basename = Path(member.name).name
                match = PHOTO_NAME.fullmatch(basename)
                if match is None or not member.isfile():
                    continue
                photo_subject, photo_session, _, tilt, yaw = match.groups()
                if (photo_subject, photo_session) != (subject, session):
                    raise ValueError(f'Inconsistent source labels: {basename}')
                location = Path('images') / basename
                with archive.extractfile(member) as photo:
                    (args.workspace / location).write_bytes(photo.read())
                rows.append({'id': basename, 'path': location.as_posix(), 'group': f'pointing04-{subject}',
                             'verticalAngle': int(tilt), 'horizontalAngle': int(yaw)})
        if len(rows) != 93:
            raise ValueError(f'Expected 93 source photos in {name}, got {len(rows)}')
        return rows

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = sorted((row for group in executor.map(load_series, series) for row in group), key=lambda row: row['id'])
    if len({row['id'] for row in rows}) != 2790:
        raise ValueError('Expected exactly 2,790 unique photos')
    with (args.workspace / 'manifest.jsonl').open('w') as manifest:
        for row in rows:
            manifest.write(json.dumps(row) + '\n')
    print(f'Prepared {len(rows)} photos across {len({row["group"] for row in rows})} participants', flush=True)


if __name__ == '__main__':
    main()
