import { faceGeometry, reliablePoint, type Landmark, type TrackingFrame } from './features';

export const HEAD_TILT_FEATURES = {
  face: ['pitch', 'absYaw', 'absRoll', 'foreheadHeight', 'noseHeight', 'mouthHeight', 'chinHeight', 'noseOffset', 'noseDepth', 'chinDepth'],
  pose: ['noseHeight', 'noseOffset', 'noseDepth', 'earHeight', 'earOffset', 'earDepth', 'sideLength', 'farEyeSpan', 'hasFarEye'],
} as const;

export type HeadTiltInput = keyof typeof HEAD_TILT_FEATURES;
export type HeadTiltFeatures = { kind: HeadTiltInput; features: number[] };

export function headTiltInput(frame: TrackingFrame): HeadTiltFeatures | null {
  const face = faceTiltFeatures(frame);
  if (face) return { kind: 'face', features: face };
  const pose = poseTiltFeatures(frame);
  return pose ? { kind: 'pose', features: pose } : null;
}

function usable(point: Landmark | undefined): point is Landmark {
  return !!point && [point.x, point.y, point.z].every(Number.isFinite)
    && point.x > .01 && point.x < .99 && point.y > .01 && point.y < .99;
}

export function faceTiltFeatures(frame: TrackingFrame): number[] | null {
  const { width, height, faceMatrix } = frame;
  if (!faceMatrix || faceMatrix.length !== 16 || !faceMatrix.every(Number.isFinite)) return null;
  const [eyeA, eyeB, nose, forehead, mouth, chin] = [33, 263, 1, 10, 13, 152].map(index => frame.face[index]);
  if (!usable(eyeA) || !usable(eyeB) || !usable(nose) || !usable(forehead) || !usable(mouth) || !usable(chin)) return null;
  const geometry = faceGeometry(frame);
  if (!geometry || geometry.eyePx < 12) return null;

  // Normalize measurements to the eye span and rotate the axes with the eyes.
  const span = geometry.eyePx;
  const direction = Math.sign(eyeB.x - eyeA.x) || 1;
  const sideX = (eyeB.x - eyeA.x) * width / span * direction;
  const sideY = (eyeB.y - eyeA.y) * height / span * direction;
  const x = (eyeA.x + eyeB.x) / 2;
  const y = (eyeA.y + eyeB.y) / 2;
  const z = (eyeA.z + eyeB.z) / 2;
  const vertical = (point: Landmark) => ((point.y - y) * height * sideX - (point.x - x) * width * sideY) / span;
  const noseOffset = Math.abs(((nose.x - x) * width * sideX + (nose.y - y) * height * sideY) / span);
  return [geometry.pitch, Math.abs(geometry.yaw), Math.abs(geometry.roll), vertical(forehead), vertical(nose),
    vertical(mouth), vertical(chin), noseOffset, (nose.z - z) * width / span, (chin.z - z) * width / span];
}

export function poseTiltFeatures(frame: TrackingFrame): number[] | null {
  const { width, height, pose } = frame;
  const nose = pose[0];
  if (!reliablePoint(nose) || !usable(nose)) return null;
  const pairs = [[2, 7, 5], [5, 8, 2]].flatMap(([eyeIndex, earIndex, farEyeIndex]) => {
    const eye = pose[eyeIndex!];
    const ear = pose[earIndex!];
    return reliablePoint(eye) && reliablePoint(ear) && usable(eye) && usable(ear)
      ? [{ eye, ear, farEye: pose[farEyeIndex!] }] : [];
  });
  // The same head measurements work on either side of the camera.
  pairs.sort((a, b) => (a.eye.z + a.ear.z) - (b.eye.z + b.ear.z));
  const near = pairs[0];
  if (!near) return null;
  const { eye, ear, farEye } = near;
  const sideLength = Math.hypot((ear.x - eye.x) * width, (ear.y - eye.y) * height);
  const scale = Math.max(sideLength, Math.hypot((nose.x - eye.x) * width, (nose.y - eye.y) * height));
  if (scale < 12) return null;
  const oppositeEye = reliablePoint(farEye) && usable(farEye)
    ? Math.hypot((eye.x - farEye.x) * width, (eye.y - farEye.y) * height) / scale : 0;
  return [(nose.y - eye.y) * height / scale, Math.abs(nose.x - eye.x) * width / scale, (nose.z - eye.z) * width / scale,
    (ear.y - eye.y) * height / scale, Math.abs(ear.x - eye.x) * width / scale, (ear.z - eye.z) * width / scale,
    sideLength / scale, oppositeEye, oppositeEye > 0 ? 1 : 0];
}
