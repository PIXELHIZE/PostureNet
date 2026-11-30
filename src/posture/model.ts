import type { InferenceSession } from 'onnxruntime-web';
import { HEAD_TILT_FEATURES, type HeadTiltFeatures, type HeadTiltInput } from './headTilt';
import { FEATURE_NAMES, type PostureView } from './features';
import type { BinaryPosturePrediction } from './monitor';

const STATIC_LABELS = ['neutral', 'forward'] as const;
type StaticView = 'front' | 'profile';
type TiltSession = { session: InferenceSession; cutoff: number };

async function readMetadata(directory: string, missing: string, invalid: string): Promise<Record<string, unknown>> {
  const response = await fetch(`${directory}/model.json`);
  if (!response.ok || !response.headers.get('content-type')?.includes('json')) throw new Error(missing);
  const metadata: unknown = await response.json();
  if (!metadata || typeof metadata !== 'object') throw new Error(invalid);
  return metadata as Record<string, unknown>;
}

async function loadSession(url: string) {
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.wasmPaths = new URL('/vendor/onnx/', location.origin).href;
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
  if (!session.inputNames.includes('features') || !session.outputNames.includes('logits')) {
    await session.release();
    throw new Error('모델 입출력 이름이 맞지 않습니다.');
  }
  return session;
}

function validStaticMetadata(meta: Record<string, unknown>, view: StaticView): boolean {
  const finiteVector = (value: unknown, positive = false): boolean => Array.isArray(value)
    && value.length === FEATURE_NAMES.length
    && value.every(item => typeof item === 'number' && Number.isFinite(item) && (!positive || item > 0));
  const maskedIndices = view === 'profile' ? [8] : [];
  const mask = FEATURE_NAMES.map((_, index) => maskedIndices.includes(index) ? 0 : 1);
  return meta.schemaVersion === 1 && meta.trained === true && meta.modelType === 'static-mlp' && meta.view === view
    && meta.inputName === 'features' && meta.outputName === 'logits' && meta.inputTransform === 'raw-features-normalization-embedded'
    && JSON.stringify(meta.featureNames) === JSON.stringify(FEATURE_NAMES)
    && JSON.stringify(meta.labels) === JSON.stringify(STATIC_LABELS)
    && JSON.stringify(meta.inputShape) === JSON.stringify([null, FEATURE_NAMES.length])
    && meta.modelFile === 'posture-static.onnx'
    && finiteVector(meta.featureMean) && finiteVector(meta.featureStd, true)
    && JSON.stringify(meta.normalizedClamp) === JSON.stringify([-10, 10])
    && JSON.stringify(meta.featureMask) === JSON.stringify(mask)
    && JSON.stringify(meta.droppedFeatureIndices) === JSON.stringify(maskedIndices);
}

async function loadStatic(view: StaticView) {
  const directory = `/models/custom-static/${view}`;
  const direction = view === 'front' ? '정면' : '측면';
  const invalid = `공개 데이터 ${direction} 모델의 형식이 앱과 맞지 않습니다.`;
  const meta = await readMetadata(directory, `공개 데이터로 학습한 ${direction} 모델 파일을 찾지 못했습니다.`, invalid);
  if (!validStaticMetadata(meta, view)) throw new Error(invalid);
  return loadSession(`${directory}/posture-static.onnx`);
}

async function loadTilt(kind: HeadTiltInput): Promise<TiltSession> {
  const directory = `/models/head-tilt/${kind}`;
  const invalid = '고개 숙임 모델의 형식이 앱과 맞지 않습니다.';
  const meta = await readMetadata(directory, '고개 숙임 모델 파일을 찾지 못했습니다.', invalid);
  const cutoff = meta.downCutoff;
  if (meta.schemaVersion !== 1 || meta.trained !== true || meta.modelType !== 'head-tilt-mlp' || meta.inputKind !== kind
    || meta.modelFile !== 'head-tilt.onnx' || JSON.stringify(meta.labels) !== JSON.stringify(['other', 'down'])
    || JSON.stringify(meta.featureNames) !== JSON.stringify(HEAD_TILT_FEATURES[kind])
    || typeof cutoff !== 'number' || !Number.isFinite(cutoff) || cutoff <= .5 || cutoff >= 1) {
    throw new Error(invalid);
  }
  return { session: await loadSession(`${directory}/head-tilt.onnx`), cutoff };
}

async function runBinaryModel(session: InferenceSession, features: number[], width: number) {
  if (features.length !== width || !features.every(Number.isFinite)) return;
  const { Tensor } = await import('onnxruntime-web/wasm');
  const result = await session.run({ features: new Tensor('float32', Float32Array.from(features), [1, width]) });
  const values = result.logits.data as Float32Array;
  if (values.length !== 2 || !values.every(Number.isFinite)) throw new Error('모델 출력이 올바르지 않습니다.');
  return { first: values[0]!, second: values[1]! };
}

export class PostureModels {
  private staticSessions: Partial<Record<StaticView, InferenceSession>> = {};
  private tiltSessions: Record<HeadTiltInput, TiltSession> | undefined;
  private loading: Promise<void> | undefined;
  private translationBusy = false;

  load(): Promise<void> {
    this.loading ??= this.loadMissing().finally(() => { this.loading = undefined; });
    return this.loading;
  }

  private async loadMissing() {
    this.staticSessions.front ??= await loadStatic('front');
    this.staticSessions.profile ??= await loadStatic('profile');
    if (this.tiltSessions) return;
    const face = await loadTilt('face');
    try {
      this.tiltSessions = { face, pose: await loadTilt('pose') };
    } catch (error) {
      await face.session.release();
      throw error;
    }
  }

  async predictTranslation(features: number[], view: PostureView): Promise<BinaryPosturePrediction | undefined> {
    const session = this.staticSessions[view === 'front' ? 'front' : 'profile'];
    if (!session || this.translationBusy) return;
    this.translationBusy = true;
    try {
      const scores = await runBinaryModel(session, features, FEATURE_NAMES.length);
      if (!scores) return;
      const { first, second } = scores;
      return {
        label: first >= second ? 'neutral' : 'forward',
        confidence: 1 / (1 + Math.exp(-Math.abs(first - second))),
      };
    } finally {
      this.translationBusy = false;
    }
  }

  async predictDown(input: HeadTiltFeatures): Promise<number | undefined> {
    const model = this.tiltSessions?.[input.kind];
    if (!model) return;
    const scores = await runBinaryModel(model.session, input.features, HEAD_TILT_FEATURES[input.kind].length);
    if (!scores) return;
    const score = 1 / (1 + Math.exp(scores.first - scores.second));
    return score >= model.cutoff ? score : undefined;
  }
}
