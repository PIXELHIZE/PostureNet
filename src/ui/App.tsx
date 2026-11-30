import { useRef, useState } from 'react'
import { isAlertPosture, POSTURE_ALERT_MS } from '../posture/monitor'
import { POSTURE_REMINDER } from '../posture/notifications'
import { usePostureCamera } from '../camera/usePostureCamera'

function duration(ms: number) {
  const seconds = Math.floor(ms / 1000)
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`
}

const statusLabels = {
  idle: '자세를 찾는 중',
  'tracking-lost': '자세를 찾는 중',
  neutral: '평소 자세',
  down: '고개를 숙인 자세',
  forward: '머리가 앞으로 나온 자세',
}
const viewLabels = { front: '정면', left: '왼쪽 측면', right: '오른쪽 측면' }

export default function App() {
  const camera = usePostureCamera()
  const settings = useRef<HTMLDialogElement>(null)
  const [enablingNotifications, setEnablingNotifications] = useState(false)
  const { state } = camera
  const running = camera.cameraStatus === 'running'
  const starting = camera.cameraStatus === 'starting'
  const status = running ? state?.status ?? 'idle' : 'idle'
  const trackingPaused = running && Boolean(state?.trackingPaused)
  const needsAttention = isAlertPosture(status)
  const alertSeconds = POSTURE_ALERT_MS / 1000
  const elapsed = running ? Math.min(alertSeconds, (state?.attentionMs ?? 0) / 1000) : 0
  const alertReached = needsAttention && elapsed >= alertSeconds
  const view = state?.view
  const displayedView = view && view !== 'front' && camera.mirrored ? view === 'left' ? 'right' : 'left' : view
  const isMeasured = status === 'neutral' || needsAttention
  const postureLabel = !running ? '측정 전'
    : trackingPaused ? '인식 일시 정지'
    : state?.headDown && status === 'forward' ? '머리가 앞으로 나오고 고개를 숙인 자세'
    : statusLabels[status]
  const modelScore = isMeasured && !trackingPaused && state ? Math.round(state.confidence * 100) : null
  const trackingHint = running && !isMeasured && !trackingPaused
    ? state?.message || '머리와 어깨가 화면에 보이도록 앉아 주세요.'
    : null
  const permission = camera.notificationPermission
  const notificationHint = permission === 'denied' ? '주소창에서 알림 권한을 허용해 주세요.'
    : permission === 'unsupported' ? '이 브라우저에서는 설정에서 알림 소리를 켤 수 있어요.'
    : running && camera.backgroundMode === 'foreground' ? '이 브라우저에서는 탭이 보일 때만 자세를 분석해요.'
    : null

  async function enableNotifications() {
    setEnablingNotifications(true)
    try { await camera.enableNotifications() }
    finally { setEnablingNotifications(false) }
  }

  return <>
    <header className="app-header">
      <div className="shell header-inner">
        <span className="wordmark"><img src="/favicon.svg" width="32" height="32" alt="" />PostureNet</span>
        <button type="button" className="settings-button" aria-haspopup="dialog" onClick={() => settings.current?.showModal()}>
          <span className="sliders" aria-hidden="true"><i /><i /></span>설정
        </button>
      </div>
    </header>

    <main className="shell monitor">
      <h1>자세 모니터</h1>
      <div className="dashboard">
        <section className="camera-card" aria-label="카메라">
          <div className={`camera-frame ${running ? 'running' : ''}`}>
            <video ref={camera.videoRef} autoPlay playsInline muted aria-label="웹캠 실시간 영상" className={camera.mirrored ? 'mirrored' : undefined} />
            <canvas ref={camera.canvasRef} aria-hidden="true" className={camera.mirrored ? 'mirrored' : undefined} hidden={!camera.overlay || !running} />
            {!running && <div className="camera-placeholder">
              <svg className="framing-guide" viewBox="0 0 144 104" fill="none" aria-hidden="true">
                <path className="guide-corners" d="M4 25V13a8 8 0 0 1 8-8h15m90 0h15a8 8 0 0 1 8 8v12m0 54v12a8 8 0 0 1-8 8h-15m-90 0H12a8 8 0 0 1-8-8V79" />
                <ellipse cx="72" cy="38" rx="13" ry="16" />
                <path d="M42 80c2-12 13-20 30-20s28 8 30 20" />
              </svg>
              {starting && <p className="loading-status" role="status">{camera.modelStatus}</p>}
              {starting
                ? <button type="button" className="camera-secondary" onClick={camera.stop}>연결 취소</button>
                : <button type="button" className="camera-start" onClick={() => void camera.start()}>
                    <span className="play-icon" aria-hidden="true" />카메라 켜기
                  </button>}
            </div>}
            {running && displayedView && <span className="view-label">{viewLabels[displayedView]}</span>}
            {running && <button type="button" className="camera-secondary camera-stop" onClick={camera.stop}>
              <span className="stop-icon" aria-hidden="true" />카메라 끄기
            </button>}
          </div>
          {camera.error && <p className="inline-error camera-error" role="alert">{camera.error}</p>}
        </section>

        <section className="measurement-card" aria-labelledby="posture-heading">
          <div className="posture-readout" data-state={needsAttention ? 'attention' : status === 'neutral' ? 'neutral' : undefined}>
            <h2 id="posture-heading">현재 자세</h2>
            <p className="posture-value" aria-live="polite">{postureLabel}</p>
            {modelScore !== null && <p className="readout-context">모델 점수 {modelScore}%</p>}
            {trackingHint && <p className="readout-context">{trackingHint}</p>}
          </div>

          <div className="timer" data-attention={needsAttention || trackingPaused}>
            <label htmlFor="posture-timer">주의 자세 지속 시간</label>
            <div className="timer-value" aria-hidden="true"><strong>{elapsed.toFixed(1)}</strong><span>/ {alertSeconds}초</span></div>
            <progress id="posture-timer" value={elapsed} max={alertSeconds} aria-valuetext={`${alertSeconds}초 중 ${Math.floor(elapsed)}초`} />
            <p className="timer-hint" role="status">
              {trackingPaused ? '다시 감지되면 이어서 셉니다.' : alertReached ? POSTURE_REMINDER : null}
            </p>
          </div>

          <div className="notification-controls">
            <h3>브라우저 알림</h3>
            {permission === 'default'
              ? <button type="button" disabled={enablingNotifications} onClick={() => void enableNotifications()}>{enablingNotifications ? '확인 중' : '알림 켜기'}</button>
              : <span className="notification-state">{{ granted: '켜짐', denied: '차단됨', unsupported: '지원 안 됨' }[permission]}</span>}
            {camera.notificationError ? <p className="inline-error" role="alert">{camera.notificationError}</p>
              : notificationHint && <p className="notification-hint">{notificationHint}</p>}
          </div>
        </section>
      </div>

    </main>

    <dialog ref={settings} aria-labelledby="settings-heading" onClick={event => {
      if (event.target === event.currentTarget) event.currentTarget.close()
    }}>
      <div className="settings-content">
        <header className="settings-header">
          <h2 id="settings-heading">설정</h2>
          <button type="button" className="close-button" aria-label="닫기" onClick={() => settings.current?.close()}>×</button>
        </header>

        <div className="setting-field">
          <label htmlFor="camera-device">카메라</label>
          <select id="camera-device" disabled={running || starting} value={camera.selectedDevice} onChange={event => camera.setSelectedDevice(event.target.value)}>
            <option value="">기본 카메라</option>
            {camera.devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>{device.label || `카메라 ${index + 1}`}</option>)}
          </select>
          {(running || starting) && <p className="field-note">카메라를 끈 뒤 선택할 수 있어요.</p>}
        </div>
        <div className="toggle-list">
          <label>화면 좌우 반전<input type="checkbox" checked={camera.mirrored} onChange={event => camera.setMirrored(event.target.checked)} /></label>
          <label>인식 위치 표시<input type="checkbox" checked={camera.overlay} onChange={event => camera.setOverlay(event.target.checked)} /></label>
          <label>알림 소리<input type="checkbox" checked={camera.sound} onChange={event => camera.setSound(event.target.checked)} /></label>
        </div>

        <details className="settings-section">
          <summary>세션 기록</summary>
          <dl className="session-stats">
            <div><dt>분석 시간</dt><dd>{duration(camera.stats.monitoredMs)}</dd></div>
            <div><dt>주의 자세</dt><dd>{duration(camera.stats.forwardMs + camera.stats.downMs)}</dd></div>
            <div><dt>알림</dt><dd>{camera.stats.alerts}회</dd></div>
          </dl>
          <div className="settings-actions">
            <button type="button" onClick={camera.exportSession} disabled={camera.stats.monitoredMs === 0 && camera.recent.length === 0}>기록 내려받기</button>
            <button type="button" onClick={camera.resetStats}>기록 초기화</button>
          </div>
        </details>
      </div>
    </dialog>
  </>
}
