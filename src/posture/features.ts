/** Feature order shared by the browser and the PostureNet training pipeline. */
export const FEATURE_NAMES = [
  'headX', 'headY', 'headZ', 'earX', 'earY', 'earZ',
  'faceScale', 'pitch', 'yaw', 'roll', 'shoulderTilt', 'shoulderScale',
] as const;

/** Facing direction in the original, unmirrored camera image. */
export type PostureView = 'front' | ProfileSide;
export type ProfileSide = 'left' | 'right';
export type Landmark = {
  x: number;
  y: number;
  z: number;
  visibility?: number;
  presence?: number;
};
export type TrackingFrame = {
  timestamp: number;
  width: number;
  height: number;
  pose: Landmark[];
  face: Landmark[];
  /** MediaPipe's 4×4 facial transformation matrix in column-major order. */
  faceMatrix?: number[];
};
type TrackedPoints = {
  nose: Landmark;
  leftEar: Landmark;
  rightEar: Landmark;
  leftShoulder: Landmark;
  rightShoulder: Landmark;
  activeSide?: ProfileSide;
  /** Only observed, reliable points are connected in a profile overlay. */
  segments?: [Landmark, Landmark][];
};
export type FeatureExtraction = {
  features: number[];
  confidence: number;
  valid: boolean;
  reason: string;
  points: TrackedPoints | null;
  view?: PostureView;
};

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));
const finitePoint = (point: Landmark | undefined): point is Landmark =>
  !!point && [point.x, point.y, point.z].every(Number.isFinite);
const pointConfidence = (point: Landmark) => Math.min(point.visibility ?? 1, point.presence ?? 1);
export const reliablePoint = (point: Landmark | undefined): point is Landmark =>
  finitePoint(point) && Number.isFinite(pointConfidence(point)) && pointConfidence(point) >= 0.55;
const clippedPoint = (point: Landmark) => point.x < 0.025 || point.x > 0.975 || point.y < 0.025 || point.y > 0.975;
export const unavailableFeatures = (reason: string): FeatureExtraction => ({
  features: [], confidence: 0, valid: false, reason, points: null,
});

type FaceGeometry = { eyePx: number; pitch: number; yaw: number; roll: number };
export function faceGeometry(frame: TrackingFrame): FaceGeometry | null {
  const eyeA = frame.face[33], eyeB = frame.face[263], nose = frame.face[1], chin = frame.face[152];
  if (![eyeA, eyeB, nose, chin].every(finitePoint)) return null;
  const eyePx = Math.hypot((eyeB!.x - eyeA!.x) * frame.width, (eyeB!.y - eyeA!.y) * frame.height);
  if (eyePx < 8) return null;
  const eyeCenterX = (eyeA!.x + eyeB!.x) / 2, eyeCenterY = (eyeA!.y + eyeB!.y) / 2;
  let pitch = Math.atan2((nose!.y - eyeCenterY) / Math.max(0.01, chin!.y - eyeCenterY) - 0.4, 1);
  let yaw = Math.atan2((nose!.x - eyeCenterX) * frame.width * 2.5, eyePx);
  let roll = Math.atan2((eyeB!.y - eyeA!.y) * frame.height * Math.sign(eyeB!.x - eyeA!.x), Math.abs(eyeB!.x - eyeA!.x) * frame.width);
  const matrix = frame.faceMatrix;
  if (matrix?.length === 16 && matrix.every(Number.isFinite)) {
    const xLength = Math.hypot(matrix[0]!, matrix[1]!, matrix[2]!);
    const yLength = Math.hypot(matrix[4]!, matrix[5]!, matrix[6]!);
    const zLength = Math.hypot(matrix[8]!, matrix[9]!, matrix[10]!);
    if (Math.min(xLength, yLength, zLength) > 1e-6) {
      yaw = Math.asin(clamp(-matrix[2]! / xLength, -1, 1));
      pitch = Math.atan2(matrix[6]! / yLength, matrix[10]! / zLength);
      roll = Math.atan2(matrix[1]! / xLength, matrix[0]! / xLength);
    }
  }
  return { eyePx, pitch, yaw, roll };
}

/**
 * Front geometry retains the training contract. Profile geometry uses one
 * visible ear/shoulder pair and head length, never a guessed hidden shoulder.
 * Neither view estimates a clinical CVA angle or a medical diagnosis.
 */
export function extractFeatures(frame: TrackingFrame, options: { preferredSide?: ProfileSide } = {}): FeatureExtraction {
  if (![frame.width, frame.height, frame.timestamp].every(Number.isFinite)
    || frame.width <= 0 || frame.height <= 0) return unavailableFeatures('카메라 영상 정보를 확인해 주세요.');
  const nose = frame.pose[0], leftEar = frame.pose[7], rightEar = frame.pose[8];
  const leftShoulder = frame.pose[11], rightShoulder = frame.pose[12];
  if (!reliablePoint(nose)) return unavailableFeatures('코와 귀, 어깨가 보이도록 카메라와 조명을 확인해 주세요.');
  if (clippedPoint(nose)) return unavailableFeatures('머리와 어깨가 잘리지 않도록 카메라에서 조금 떨어져 주세요.');
  const face = faceGeometry(frame);
  const candidates = [
    { side: 'left' as const, ear: leftEar, shoulder: leftShoulder },
    { side: 'right' as const, ear: rightEar, shoulder: rightShoulder },
  ].filter((pair): pair is { side: ProfileSide; ear: Landmark; shoulder: Landmark } =>
    reliablePoint(pair.ear) && reliablePoint(pair.shoulder));
  candidates.sort((a, b) => {
    const difference = Math.min(pointConfidence(b.ear), pointConfidence(b.shoulder)) - Math.min(pointConfidence(a.ear), pointConfidence(a.shoulder));
    // Prefer the visible side; depth is only a tie-breaker, never the scale.
    return Math.abs(difference) >= 0.03 ? difference : (a.ear.z + a.shoulder.z) - (b.ear.z + b.shoulder.z);
  });
  if (!candidates.length) return unavailableFeatures('같은 쪽 귀와 어깨가 함께 보이도록 카메라 위치를 맞춰 주세요.');
  // Keep using the visible ear and shoulder pair while it remains reliable.
  const active = candidates.find(pair => pair.side === options.preferredSide) ?? candidates[0]!;
  const headDx = (nose.x - active.ear.x) * frame.width;
  const headDy = (nose.y - active.ear.y) * frame.height;
  const headLength = Math.hypot(headDx, headDy);
  const bothShoulders = reliablePoint(leftShoulder) && reliablePoint(rightShoulder);
  // A narrow shoulder projection adds whole-body profile evidence; clear head
  // rotation is also supported below. Unreliable far-side points are not used.
  const shoulderHorizontal = bothShoulders ? Math.abs(rightShoulder.x - leftShoulder.x) * frame.width : null;
  const shoulderToHead = shoulderHorizontal === null ? null : shoulderHorizontal / Math.max(headLength, 1);
  const profileTorso = shoulderToHead !== null && shoulderToHead < 1.85;
  const absentFarPair = candidates.length === 1;
  const farEar = active.side === 'left' ? rightEar : leftEar;
  const earVisibilityDifference = !reliablePoint(farEar) || pointConfidence(active.ear) - pointConfidence(farEar) >= 0.18;
  const horizontalHead = headLength >= 12 && Math.abs(headDx) / headLength >= 0.3 && Math.abs(headDx) >= 8;
  const turnedFace = !!face && Math.abs(face.yaw) >= 0.6;
  const frontalFace = !!face && Math.abs(face.yaw) < 0.45;
  const earsReliable = reliablePoint(leftEar) && reliablePoint(rightEar);
  const earSpan = earsReliable ? Math.abs(leftEar.x - rightEar.x) * frame.width : 0;
  const noseOutsideEarSpan = earsReliable && (
    nose.x < Math.min(leftEar.x, rightEar.x) - headLength / frame.width * 0.1
    || nose.x > Math.max(leftEar.x, rightEar.x) + headLength / frame.width * 0.1
  );
  const poseHeadTurn = noseOutsideEarSpan && earSpan < headLength * 1.4;
  // A head-only turn can be a profile view even when both shoulders are visible.
  const profileEvidence = horizontalHead && (turnedFace || poseHeadTurn || profileTorso || (absentFarPair && earVisibilityDifference));

  if (profileEvidence && (!frontalFace || profileTorso)) {
    if (clippedPoint(active.ear) || clippedPoint(active.shoulder)) return unavailableFeatures('보이는 쪽 귀와 어깨가 화면 안에 들어오게 카메라를 맞춰 주세요.');
    const direction = Math.sign(headDx);
    const view: PostureView = direction < 0 ? 'left' : 'right';
    const offset = direction * (active.ear.x - active.shoulder.x) * frame.width / headLength;
    const neckRatio = (active.shoulder.y - active.ear.y) * frame.height / headLength;
    const headPitch = Math.atan2(headDy, Math.abs(headDx));
    if (neckRatio < 0.3 || neckRatio > 6 || headLength > frame.width * 0.4) return unavailableFeatures('귀와 어깨가 함께 잘 보이는 측면으로 카메라를 맞춰 주세요.');
    const scale = headLength / frame.width;
    const features = [
      direction * (nose.x - active.shoulder.x) / scale,
      (nose.y - active.shoulder.y) * frame.height / headLength,
      (nose.z - active.shoulder.z) / scale,
      offset, -neckRatio, (active.ear.z - active.shoulder.z) / scale,
      1, headPitch, direction, 0, 0, scale,
    ];
    const points: TrackedPoints = {
      nose, leftEar: reliablePoint(leftEar) ? leftEar : active.ear,
      rightEar: reliablePoint(rightEar) ? rightEar : active.ear,
      leftShoulder: reliablePoint(leftShoulder) ? leftShoulder : active.shoulder,
      rightShoulder: reliablePoint(rightShoulder) ? rightShoulder : active.shoulder,
      activeSide: active.side,
      segments: [[nose, active.ear], [active.ear, active.shoulder]],
    };
    return {
      features, confidence: Math.min(pointConfidence(nose), pointConfidence(active.ear), pointConfidence(active.shoulder)),
      valid: features.every(Number.isFinite), reason: '', points, view,
    };
  }

  const posePoints = [nose, leftEar, rightEar, leftShoulder, rightShoulder];
  if (!posePoints.every(reliablePoint)) return unavailableFeatures('정면은 양쪽 어깨를, 측면은 보이는 쪽 귀와 어깨를 화면에 맞춰 주세요.');
  if (posePoints.some(point => clippedPoint(point!))) return unavailableFeatures('얼굴과 어깨가 잘리지 않도록 카메라에서 조금 떨어져 주세요.');
  if (!face) return unavailableFeatures('얼굴을 찾고 있어요. 정면 또는 귀와 어깨가 보이는 측면을 향해 주세요.');
  if (Math.abs(face.yaw) > 0.6) return unavailableFeatures('정면 또는 어깨까지 함께 돌아간 측면으로 앉아 주세요.');
  const shoulderPx = Math.hypot((rightShoulder!.x - leftShoulder!.x) * frame.width, (rightShoulder!.y - leftShoulder!.y) * frame.height);
  const shoulderScale = shoulderPx / frame.width;
  if (shoulderScale < 0.12 || shoulderPx < 35) return unavailableFeatures('카메라에 조금 더 가까이 앉아 주세요.');
  const centerX = (leftShoulder!.x + rightShoulder!.x) / 2;
  const centerY = (leftShoulder!.y + rightShoulder!.y) / 2;
  const centerZ = (leftShoulder!.z + rightShoulder!.z) / 2;
  const earX = (leftEar!.x + rightEar!.x) / 2, earY = (leftEar!.y + rightEar!.y) / 2, earZ = (leftEar!.z + rightEar!.z) / 2;
  const features = [
    (nose.x - centerX) / shoulderScale, (nose.y - centerY) * frame.height / shoulderPx,
    (nose.z - centerZ) / shoulderScale, (earX - centerX) / shoulderScale,
    (earY - centerY) * frame.height / shoulderPx, (earZ - centerZ) / shoulderScale,
    face.eyePx / shoulderPx, face.pitch, face.yaw, face.roll,
    Math.atan2((rightShoulder!.y - leftShoulder!.y) * frame.height * Math.sign(rightShoulder!.x - leftShoulder!.x), Math.abs(rightShoulder!.x - leftShoulder!.x) * frame.width),
    shoulderScale,
  ];
  if (!features.every(Number.isFinite)) return unavailableFeatures('자세 좌표를 다시 확인하고 있어요.');
  if (features[1]! > -0.1 || features[1]! < -2.8 || features[6]! < 0.08 || features[6]! > 0.95) return unavailableFeatures('얼굴과 양쪽 어깨가 함께 보이도록 카메라를 맞춰 주세요.');
  return {
    features, confidence: Math.min(...posePoints.map(point => pointConfidence(point!))), valid: true, reason: '', view: 'front',
    points: { nose, leftEar: leftEar!, rightEar: rightEar!, leftShoulder: leftShoulder!, rightShoulder: rightShoulder! },
  };
}
