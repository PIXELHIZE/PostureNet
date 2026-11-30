import { FaceLandmarker, FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import { readCameraFrames, type TrackInput, type TrackProcessor, type VisionRequest, type VisionResponse } from './transport';

let pose: PoseLandmarker | null = null;
let face: FaceLandmarker | null = null;
let trackInput: { controller: AbortController; track?: MediaStreamTrack } | null = null;
const processor = (self as unknown as { MediaStreamTrackProcessor?: TrackProcessor }).MediaStreamTrackProcessor;
const scope = self as unknown as {
  onmessage: (event: MessageEvent<VisionRequest>) => void;
  postMessage: (message: VisionResponse) => void;
};

function detect(bitmap: ImageBitmap, timestamp: number) {
  if (!pose) return;
  const p = pose.detectForVideo(bitmap, timestamp);
  let f: ReturnType<FaceLandmarker['detectForVideo']> | undefined;
  try { f = face?.detectForVideo(bitmap, timestamp); } catch { /* Pose tracking remains usable. */ }
  scope.postMessage({ type: 'result', timestamp, width: bitmap.width, height: bitmap.height,
    pose: p.landmarks[0] ?? [], face: f?.faceLandmarks[0] ?? [],
    faceMatrix: f?.facialTransformationMatrixes[0]?.data,
    people: Math.max(p.landmarks.length, f?.faceLandmarks.length ?? 0),
  });
}

async function readTrack(data: TrackInput) {
  const controller = new AbortController();
  const input = { controller, track: data.track };
  trackInput = input;
  let detectionFailed = false;
  try {
    const readable = data.readable ?? (processor && data.track ? new processor({ track: data.track, maxBufferSize: 1 }).readable : null);
    if (!readable) return;
    await readCameraFrames(readable, data.timeOrigin, controller.signal, async (frame, timestamp) => {
      const bitmap = await createImageBitmap(frame);
      try {
        if (!controller.signal.aborted) detect(bitmap, timestamp);
      } catch (error) {
        detectionFailed = true;
        scope.postMessage({ type: 'error', message: String(error) });
        controller.abort();
      } finally { bitmap.close(); }
    });
  } catch { /* The page can switch to visible-tab video capture. */ }
  finally {
    data.track?.stop();
    if (trackInput === input) {
      trackInput = null;
      if (!detectionFailed) scope.postMessage({ type: 'input-ended' });
    }
  }
}

scope.onmessage = async ({ data }) => {
  if (data.type === 'init') {
    try {
      const vision = await FilesetResolver.forVisionTasks(`${data.baseUrl}/vendor/mediapipe`);
      if (typeof OffscreenCanvas === 'undefined') throw new Error('이 브라우저에서 WebGL2 카메라 분석을 실행할 수 없습니다.');
      const probe = new OffscreenCanvas(1, 1);
      const gl = probe.getContext('webgl2');
      if (!gl) throw new Error('이 브라우저에서 WebGL2를 사용할 수 없습니다. 카메라 인식에 WebGL2를 지원하는 브라우저가 필요합니다.');
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      // Inference runs inside this classic worker, separate from the interface.
      pose = await PoseLandmarker.createFromOptions(vision, {
        canvas: new OffscreenCanvas(1, 1),
        baseOptions: { modelAssetPath: `${data.baseUrl}/models/pose_landmarker_full.task`, delegate: 'GPU' },
        runningMode: 'VIDEO', numPoses: 2, minPoseDetectionConfidence: .5,
        minPosePresenceConfidence: .5, minTrackingConfidence: .5,
      });
      // Face mesh improves frontal features; its absence must never stop profile tracking.
      try {
        face = await FaceLandmarker.createFromOptions(vision, {
          canvas: new OffscreenCanvas(1, 1),
          baseOptions: { modelAssetPath: `${data.baseUrl}/models/face_landmarker.task`, delegate: 'GPU' },
          runningMode: 'VIDEO', numFaces: 2, outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: .5, minFacePresenceConfidence: .5, minTrackingConfidence: .5,
        });
      } catch { face = null; }
      scope.postMessage({ type: 'ready', workerTrackProcessor: !!processor });
    } catch (error) { scope.postMessage({ type: 'error', message: String(error) }); }
    return;
  }
  if (data.type === 'track') {
    if (trackInput) return;
    void readTrack(data);
    return;
  }
  if (data.type === 'stop') {
    const input = trackInput;
    trackInput = null;
    input?.controller.abort();
    input?.track?.stop();
    scope.postMessage({ type: 'stopped' });
    return;
  }
  if (data.type !== 'frame') return;
  const bitmap: ImageBitmap = data.bitmap;
  try {
    if (!pose || trackInput) scope.postMessage({ type: 'skip' });
    else detect(bitmap, data.timestamp);
  } catch (error) { scope.postMessage({ type: 'error', message: String(error) }); }
  finally { bitmap.close(); }
};
