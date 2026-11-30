"""Extract MediaPipe landmarks from the images in a local JSONL manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import cv2
import mediapipe as mp


def points(landmarks):
    return [
        {
            'x': point.x, 'y': point.y, 'z': point.z,
            **{name: value for name in ('visibility', 'presence')
               if (value := getattr(point, name, None)) is not None},
        }
        for point in landmarks
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--allow-without-pose', action='store_true', help='Keep face landmarks when no upper-body pose is found')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    model_dir = Path(__file__).resolve().parents[2] / 'public' / 'models'
    vision = mp.tasks.vision
    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_dir / 'pose_landmarker_full.task')),
        num_poses=2,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_dir / 'face_landmarker.task')),
        output_facial_transformation_matrixes=True,
    )
    local = threading.local()

    def initialize():
        local.pose = vision.PoseLandmarker.create_from_options(pose_options)
        local.face = vision.FaceLandmarker.create_from_options(face_options)

    def extract(row):
        metadata = {key: value for key, value in row.items() if key != 'path'}
        image_path = args.manifest.parent / row['path']
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            return {**metadata, 'error': 'decode'}
        height, width = bgr.shape[:2]
        if max(height, width) > 960:
            scale = 960 / max(height, width)
            width, height = round(width * scale), round(height * scale)
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        poses = local.pose.detect(image).pose_landmarks
        if len(poses) > 1 or (not poses and not args.allow_without_pose):
            return {**metadata, 'error': 'multiple people' if len(poses) > 1 else 'no pose'}
        face = local.face.detect(image)
        frame = {'timestamp': 0, 'width': width, 'height': height, 'pose': points(poses[0]) if poses else [],
                 'face': points(face.face_landmarks[0]) if face.face_landmarks else []}
        if len(face.facial_transformation_matrixes):
            frame['faceMatrix'] = face.facial_transformation_matrixes[0].ravel(order='F').tolist()
        return {**metadata, 'frame': frame}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs, initializer=initialize) as pool, args.output.open('w') as out:
        for index, row in enumerate(pool.map(extract, rows), 1):
            out.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            if index % 100 == 0 or index == len(rows):
                print(f'Processed {index}/{len(rows)} source images', flush=True)


if __name__ == '__main__':
    main()
