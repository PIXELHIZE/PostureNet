import { FEATURE_NAMES, type FeatureExtraction, type PostureView, type ProfileSide } from './features';

export type PostureLabel = 'neutral' | 'down' | 'forward';
export type PostureStatus = 'idle' | 'tracking-lost' | PostureLabel;
export type BinaryPosturePrediction = { label: 'neutral' | 'forward'; confidence: number };
export type PostureState = {
  status: PostureStatus;
  headDown: boolean;
  view: PostureView | null;
  message: string;
  attentionMs: number;
  trackingPaused: boolean;
  alert: boolean;
  confidence: number;
};

export const POSTURE_ALERT_MS = 8_000;
const POSTURE_CONFIRM_MS = 350;
export const MAX_FRAME_GAP_MS = 600;
const MAX_TRACKING_PAUSE_MS = 1500;
export const isAlertPosture = (status: PostureStatus): boolean => status === 'forward' || status === 'down';

const emptyState = (): PostureState => ({
  status: 'idle', headDown: false, view: null, message: '',
  attentionMs: 0, trackingPaused: false, alert: false, confidence: 0,
});

export class PostureEngine {
  private currentView: PostureView | null = null;
  private profileSide: ProfileSide | undefined;
  private lastTimestamp: number | null = null;
  private lastValidTimestamp: number | null = null;
  private episodeCandidateSince: number | null = null;
  private episodeStarted: number | null = null;
  private episodePausedAt: number | null = null;
  private alerted = false;
  private state = emptyState();

  reset(): void {
    this.currentView = null;
    this.profileSide = undefined;
    this.lastTimestamp = null;
    this.lastValidTimestamp = null;
    this.clearEpisode();
    this.state = emptyState();
  }

  get view(): PostureView | null {
    return this.state.view;
  }

  getProfileSide(view: PostureView): ProfileSide | undefined {
    return view === this.currentView ? this.profileSide : undefined;
  }

  private clearEpisode(): void {
    this.episodeCandidateSince = null;
    this.episodeStarted = null;
    this.episodePausedAt = null;
    this.alerted = false;
  }

  private pauseEpisode(lastObservedAt: number): boolean {
    if (this.episodeCandidateSince === null) return false;
    this.episodePausedAt ??= lastObservedAt;
    return true;
  }

  private resumeEpisode(timestamp: number): void {
    if (this.episodePausedAt === null) return;
    const unseenMs = Math.max(0, timestamp - this.episodePausedAt);
    if (this.episodeCandidateSince !== null) this.episodeCandidateSince += unseenMs;
    if (this.episodeStarted !== null) this.episodeStarted += unseenMs;
    this.episodePausedAt = null;
  }

  private timeClassification(status: PostureLabel, timestamp: number) {
    if (!isAlertPosture(status)) {
      this.clearEpisode();
      return { attentionMs: 0, alert: false };
    }
    this.resumeEpisode(timestamp);
    this.episodeCandidateSince ??= timestamp;
    if (timestamp - this.episodeCandidateSince < POSTURE_CONFIRM_MS) {
      return { attentionMs: 0, alert: false };
    }
    this.episodeStarted ??= timestamp;
    const attentionMs = timestamp - this.episodeStarted;
    const alert = attentionMs >= POSTURE_ALERT_MS && !this.alerted;
    this.alerted ||= alert;
    return { attentionMs, alert };
  }

  update(
    extraction: FeatureExtraction,
    timestamp: number,
    prediction?: BinaryPosturePrediction,
    headDownScore?: number,
  ): PostureState {
    const timestampValid = Number.isFinite(timestamp);
    const timeReversed = this.lastTimestamp !== null && timestamp < this.lastTimestamp;
    const view = extraction.view ?? 'front';
    const extractionValid = extraction.valid && extraction.features.length === FEATURE_NAMES.length
      && extraction.features.every(Number.isFinite) && Number.isFinite(extraction.confidence)
      && extraction.confidence >= 0.55 && timestampValid;
    if (extractionValid && !timeReversed) {
      const side = view === 'front' ? undefined : extraction.points?.activeSide;
      if (this.currentView !== view || (this.profileSide && side && this.profileSide !== side)) {
        this.clearEpisode();
        this.lastValidTimestamp = null;
      }
      this.currentView = view;
      if (view === 'front' || side) this.profileSide = side;
    }

    const translation = extractionValid && prediction
      && (prediction.label === 'neutral' || prediction.label === 'forward')
      && Number.isFinite(prediction.confidence) && prediction.confidence >= 0 && prediction.confidence <= 1
      ? prediction : undefined;
    const tilt = headDownScore !== undefined && headDownScore > 0.5 && headDownScore <= 1
      ? headDownScore : undefined;
    const lastValid = this.lastValidTimestamp;
    if (!timestampValid || timeReversed || (!translation && tilt === undefined)) {
      const trackingPaused = timestampValid && !timeReversed && lastValid !== null
        && timestamp - lastValid <= MAX_TRACKING_PAUSE_MS && this.pauseEpisode(lastValid);
      if (!trackingPaused) this.clearEpisode();
      if (timeReversed || !timestampValid) this.lastValidTimestamp = null;
      this.lastTimestamp = timestampValid ? timestamp : null;
      const reason = extractionValid ? '학습 모델의 결과를 기다리고 있어요.' : extraction.reason;
      this.state = {
        ...emptyState(), status: 'tracking-lost', view: this.currentView, trackingPaused,
        attentionMs: trackingPaused && this.episodeStarted !== null && this.episodePausedAt !== null
          ? Math.max(0, this.episodePausedAt - this.episodeStarted) : 0,
        message: reason || '얼굴과 어깨가 화면에 잘 보이는지 확인해 주세요.',
      };
      return { ...this.state };
    }
    if (this.lastTimestamp === timestamp) return { ...this.state, alert: false };
    if (lastValid !== null && timestamp - lastValid > MAX_TRACKING_PAUSE_MS) this.clearEpisode();
    else if (lastValid !== null && timestamp - lastValid > MAX_FRAME_GAP_MS) this.pauseEpisode(lastValid);
    this.lastTimestamp = timestamp;
    this.lastValidTimestamp = timestamp;

    const headDown = tilt !== undefined;
    const status: PostureLabel = translation?.label === 'forward' ? 'forward' : headDown ? 'down' : 'neutral';
    this.state = {
      ...this.timeClassification(status, timestamp), status, headDown,
      view: this.currentView, trackingPaused: false,
      message: headDown ? '학습 모델이 고개를 아래로 숙인 자세를 감지했어요.'
        : status === 'forward' ? '학습 모델이 머리가 앞으로 나온 자세로 분류했어요.' : '학습 모델이 평소 자세로 분류했어요.',
      confidence: status === 'down' ? tilt! : translation!.confidence,
    };
    return { ...this.state };
  }
}
