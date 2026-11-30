import type { TrackingFrame } from '../posture/features';

export const FRAME_INTERVAL_MS = 80;

export type TrackInput = {
  type: 'track';
  timeOrigin: number;
  track?: MediaStreamTrack;
  readable?: ReadableStream<VideoFrame>;
};

export type VisionRequest = TrackInput
  | { type: 'init'; baseUrl: string }
  | { type: 'frame'; bitmap: ImageBitmap; timestamp: number }
  | { type: 'stop' };

export type VisionResponse =
  | ({ type: 'result'; people: number } & TrackingFrame)
  | { type: 'ready'; workerTrackProcessor: boolean }
  | { type: 'error'; message: string }
  | { type: 'input-ended' | 'skip' | 'stopped' };

export type TrackProcessor = new (options: { track: MediaStreamTrack; maxBufferSize?: number }) => {
  readable: ReadableStream<VideoFrame>;
};

/** Pull frames from the track itself, independently of the preview's repaint loop. */
export function startTrackInput(worker: Worker, track: MediaStreamTrack, workerTrackProcessor: boolean): boolean {
  const timeOrigin = performance.timeOrigin;
  if (workerTrackProcessor) {
    const clone = track.clone();
    try {
      worker.postMessage({ type: 'track', track: clone, timeOrigin }, [clone as unknown as Transferable]);
      return true;
    } catch { clone.stop(); }
  }

  const processor = (globalThis as { MediaStreamTrackProcessor?: TrackProcessor }).MediaStreamTrackProcessor;
  if (!processor) return false;
  let readable: ReadableStream<VideoFrame> | undefined;
  try {
    readable = new processor({ track, maxBufferSize: 1 }).readable;
    worker.postMessage({ type: 'track', readable, timeOrigin }, [readable]);
    return true;
  } catch {
    void readable?.cancel().catch(() => {});
    return false;
  }
}

/** Consume camera frames at the analysis rate, with timestamps on the page's clock. */
export async function readCameraFrames(
  readable: ReadableStream<VideoFrame>,
  timeOrigin: number,
  signal: AbortSignal,
  onFrame: (frame: VideoFrame, timestamp: number) => Promise<void>,
) {
  const reader = readable.getReader();
  const cancel = () => { void reader.cancel().catch(() => {}); };
  const timeOffset = performance.timeOrigin - timeOrigin;
  let lastTimestamp = -Infinity;
  signal.addEventListener('abort', cancel, { once: true });
  try {
    while (!signal.aborted) {
      const { done, value: frame } = await reader.read();
      if (done) break;
      try {
        if (signal.aborted) break;
        const timestamp = timeOffset + performance.now();
        if (timestamp - lastTimestamp < FRAME_INTERVAL_MS) continue;
        lastTimestamp = timestamp;
        await onFrame(frame, timestamp);
      } finally { frame.close(); }
    }
  } finally {
    signal.removeEventListener('abort', cancel);
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
