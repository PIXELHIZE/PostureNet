import { useCallback, useEffect, useRef, useState } from 'react';
import { extractFeatures, unavailableFeatures, type FeatureExtraction, type PostureView, type TrackingFrame } from '../posture/features';
import { isAlertPosture, MAX_FRAME_GAP_MS, PostureEngine, type BinaryPosturePrediction, type PostureState, type PostureStatus } from '../posture/monitor';
import { headTiltInput } from '../posture/headTilt';
import { PostureModels } from '../posture/model';
import { FRAME_INTERVAL_MS, startTrackInput, type VisionResponse } from './transport';
import { POSTURE_REMINDER, prepareNotifications, readNotificationPermission, showPostureNotification } from '../posture/notifications';

type Stats = {monitoredMs:number;forwardMs:number;downMs:number;alerts:number;neutralMs:number};
type Recent = {id:string;at:string;text:string};
const emptyStats = ():Stats => ({monitoredMs:0,forwardMs:0,downMs:0,alerts:0,neutralMs:0});
function download(value:unknown,name:string) {
  const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function cameraError(error:unknown) {
  const name=error instanceof Error ? error.name : '';
  if(name==='NotAllowedError') return '카메라 접근이 허용되지 않았습니다. 주소창의 카메라 권한을 허용한 뒤 다시 시작해 주세요.';
  if(name==='NotFoundError') return '연결된 카메라를 찾지 못했습니다. 카메라 연결을 확인해 주세요.';
  if(name==='NotReadableError') return '카메라를 열 수 없습니다. 다른 앱이 카메라를 사용 중인지 확인해 주세요.';
  if(name==='OverconstrainedError') return '선택한 카메라를 사용할 수 없습니다. 다른 카메라를 선택해 주세요.';
  return error instanceof Error ? error.message : '카메라 분석을 시작하지 못했습니다. 다시 시도해 주세요.';
}
export function usePostureCamera() {
  const videoRef=useRef<HTMLVideoElement>(null), canvasRef=useRef<HTMLCanvasElement>(null);
  const [cameraStatus,setCameraStatus]=useState<'off'|'starting'|'running'|'error'>('off');
  const [error,setError]=useState<string|null>(null), [modelStatus,setModelStatus]=useState('');
  const [state,setState]=useState<PostureState|null>(null);
  const [devices,setDevices]=useState<MediaDeviceInfo[]>([]),[selectedDevice,setSelectedDevice]=useState('');
  const [stats,setStats]=useState<Stats>(emptyStats),[recent,setRecent]=useState<Recent[]>([]);
  const [mirrored,setMirrored]=useState(true),[overlay,setOverlay]=useState(true),[sound,setSound]=useState(false);
  const [notificationPermission,setNotificationPermission]=useState(readNotificationPermission);
  const [notificationError,setNotificationError]=useState<string|null>(null);
  const [backgroundMode,setBackgroundMode]=useState<'worker'|'foreground'>('foreground');
  const [engine] = useState(() => new PostureEngine());
  const [models] = useState(() => new PostureModels());
  const worker=useRef<Worker|null>(null),stream=useRef<MediaStream|null>(null),generation=useRef(0),raf=useRef(0);
  const lastMetric=useRef(0),lastResult=useRef(0),running=useRef(false);
  const trackInput=useRef(false), lastInvalidation=useRef(-Infinity);
  const inferenceEpoch=useRef(0),soundEnabled=useRef(false);
  const audio=useRef<AudioContext|null>(null);
  const enableNotifications=useCallback(async()=>{
    if(readNotificationPermission()==='unsupported')return;
    setNotificationError(null);
    try {
      const permission=await Notification.requestPermission();
      setNotificationPermission(permission);
      if(permission==='granted')void prepareNotifications();
    } catch { setNotificationError('브라우저 알림을 켜지 못했습니다. 알림 소리를 사용할 수 있습니다.'); }
  },[]);
  useEffect(()=>{
    const refreshPermission=()=>{
      const permission=readNotificationPermission();
      setNotificationPermission(permission);
      if(permission==='granted')void prepareNotifications();
    };
    refreshPermission();
    window.addEventListener('focus',refreshPermission);
    return ()=>window.removeEventListener('focus',refreshPermission);
  },[]);
  const changeSound=useCallback((enabled:boolean)=>{
    soundEnabled.current=enabled;
    setSound(enabled);
    if(!enabled)return;
    try {
      const context=audio.current??(audio.current=new AudioContext());
      void context.resume().catch(()=>{});
    } catch { /* A system notification can still be delivered. */ }
  },[]);
  const log=useCallback((text:string)=>setRecent(old=>[{id:crypto.randomUUID(),at:new Date().toLocaleTimeString('ko-KR',{hour:'2-digit',minute:'2-digit',second:'2-digit'}),text},...old].slice(0,20)),[]);
  const release=useCallback(()=>{
    generation.current++;running.current=false;cancelAnimationFrame(raf.current);
    const activeWorker=worker.current;
    worker.current=null;
    if(activeWorker&&trackInput.current){
      const deadline=setTimeout(()=>activeWorker.terminate(),500);
      activeWorker.onmessage=({data})=>{if(data.type==='stopped'){clearTimeout(deadline);activeWorker.terminate();}};
      try { activeWorker.postMessage({type:'stop'}); } catch { clearTimeout(deadline);activeWorker.terminate(); }
    } else activeWorker?.terminate();
    trackInput.current=false;
    stream.current?.getTracks().forEach(track=>track.stop());stream.current=null;
    if(videoRef.current) videoRef.current.srcObject=null;
    clearOverlay(canvasRef.current);
    engine.reset();
    lastMetric.current = 0;
    lastInvalidation.current = -Infinity;
    inferenceEpoch.current++;
  }, [engine]);
  const stop=useCallback(()=>{release();setState(null);setCameraStatus('off');log('카메라를 종료했습니다.');},[release,log]);
  useEffect(()=>()=>{release();const context=audio.current;audio.current=null;void context?.close().catch(()=>{});},[release]);
  const invalidate = useCallback((message: string) => {
    lastMetric.current = 0;
    inferenceEpoch.current++;
    lastInvalidation.current = performance.now();
    setState(engine.update(unavailableFeatures(message), lastInvalidation.current));
  }, [engine]);
  useEffect(()=>{
    const hidden=()=>{
      if(running.current&&document.hidden&&!trackInput.current)invalidate('이 브라우저에서는 자세 확인 탭이 보일 때 분석합니다.');
    };
    document.addEventListener('visibilitychange',hidden);
    const timer=setInterval(()=>{
      if(!running.current||performance.now()-lastResult.current<=900)return;
      invalidate(document.hidden&&!trackInput.current?'이 브라우저에서는 자세 확인 탭이 보일 때 분석합니다.':'카메라 영상이 들어오기를 기다리고 있어요.');
      clearOverlay(canvasRef.current);
    },250);
    return ()=>{document.removeEventListener('visibilitychange',hidden);clearInterval(timer);};
  },[invalidate]);
  const start=useCallback(async()=>{
    release();
    const token = generation.current;
    const isCurrent = () => token === generation.current;
    const fail = (message: string) => {
      if (!isCurrent()) return;
      release();
      setState(null);
      setCameraStatus('error');
      setError(message);
    };
    setCameraStatus('starting');setError(null);setState(null);setModelStatus('카메라 연결 중');setBackgroundMode('foreground');
    let initTimer:ReturnType<typeof setTimeout>|undefined;
    try {
      if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia) throw new Error('카메라는 localhost 또는 HTTPS 주소에서 사용할 수 있습니다.');
      const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{deviceId:selectedDevice?{exact:selectedDevice}:undefined,width:{ideal:960},height:{ideal:720},frameRate:{ideal:24,max:30},facingMode:'user'}});
      if(!isCurrent()){media.getTracks().forEach(t=>t.stop());return;}
      stream.current=media;
      const video=videoRef.current;if(!video)throw new Error('카메라 화면을 준비하지 못했습니다.');
      video.srcObject=media;await video.play();
      const availableDevices = await navigator.mediaDevices.enumerateDevices();
      if (!isCurrent()) return;
      setDevices(availableDevices.filter(device => device.kind === 'videoinput'));
      setModelStatus('자세 학습 모델 준비 중');
      await models.load();
      if(!isCurrent())return;
      setModelStatus('얼굴과 어깨 인식 모델 준비 중');
      const w=new Worker('/vision-worker.js');worker.current=w;
      let busy=false,lastSent=0,lastVideoTime=-1;
      let evaluatingView:PostureView|null=null;
      const workerTrackProcessor=await new Promise<boolean>((resolve,reject)=>{
        initTimer=setTimeout(()=>reject(new Error('모델을 불러오는 데 시간이 오래 걸립니다. npm run setup 실행 여부를 확인해 주세요.')),45000);
        w.onerror=()=>reject(new Error('분석 엔진을 시작하지 못했습니다. npm run setup 후 다시 시작해 주세요.'));
        w.onmessage=({data}: MessageEvent<VisionResponse>)=>{
          if(!isCurrent())return;
          if(data.type==='ready'){clearTimeout(initTimer);resolve(data.workerTrackProcessor);return;}
          if(data.type==='error'){reject(new Error(String(data.message).includes('WebGL2')?String(data.message).replace(/^Error:\s*/,''):'얼굴과 어깨 인식 모델을 불러오지 못했습니다. npm run setup 후 다시 시작해 주세요.'));return;}
        };
        w.postMessage({type:'init',baseUrl:location.origin});
      });
      if(!isCurrent())return;
      running.current=true;lastResult.current=performance.now();setCameraStatus('running');
      log('학습 모델로 자세 확인을 시작합니다.');
      const track=media.getVideoTracks()[0];
      track?.addEventListener('ended', () => fail('카메라 연결이 종료되었습니다. 다시 연결해 주세요.'));
      const analysisError = '영상 분석이 중단되었습니다. 카메라를 다시 시작해 주세요.';
      w.onerror = () => fail(analysisError);
      w.onmessage = async ({data}: MessageEvent<VisionResponse>) => {
        if(!isCurrent())return;
        busy=false;
        if(data.type==='error'){fail(analysisError);return;}
        if(data.type==='input-ended'&&trackInput.current){
          trackInput.current=false;
          setBackgroundMode('foreground');
          raf.current=requestAnimationFrame(pump);
          return;
        }
        if(data.type!=='result')return;
        if(document.hidden&&!trackInput.current)return;
        const receivedAt=performance.now();
        if(data.timestamp<=lastInvalidation.current||receivedAt-data.timestamp>1500)return;
        const previousView = engine.view;
        const singlePerson = data.people === 1;
        let extraction = singlePerson ? extractFeatures(data) : unavailableFeatures(data.people > 1
          ? '한 사람만 화면에 들어오도록 해 주세요.'
          : '머리와 어깨가 화면에 보이도록 앉아 주세요.');
        const observedView = extraction.view ?? previousView;
        const preferredSide = observedView && engine.getProfileSide(observedView);
        if (singlePerson && preferredSide && extraction.points?.activeSide !== preferredSide) {
          extraction = extractFeatures(data, { preferredSide });
        }
        const tiltInput = singlePerson ? headTiltInput(data) : null;
        const view = extraction.view ?? (tiltInput ? previousView : null) ?? 'front';
        const changedView = extraction.valid && view !== previousView;
        let prediction: BinaryPosturePrediction | undefined;
        let headDownScore: number | undefined;
        if(extraction.valid||tiltInput){
          if(evaluatingView===view)return;
          if(evaluatingView!==null){
            // Discard the pending result and record the new direction immediately.
            inferenceEpoch.current++;
          }else{
            const epoch=inferenceEpoch.current;
            evaluatingView=view;
            try{
              if(extraction.valid)prediction=await models.predictTranslation(extraction.features,view);
              if(tiltInput)headDownScore=await models.predictDown(tiltInput);
            }catch{
              if (epoch === inferenceEpoch.current) fail('학습 모델 추론에 실패했습니다. 카메라를 다시 시작해 주세요.');
              return;
            }finally{evaluatingView=null;}
            if(!isCurrent()||epoch!==inferenceEpoch.current||performance.now()-data.timestamp>1500)return;
            if(document.hidden&&!trackInput.current)return;
          }
        }else inferenceEpoch.current++;
        if((!extraction.valid&&headDownScore===undefined)||changedView)lastMetric.current=0;

        lastResult.current=performance.now();
        const next = engine.update(extraction, data.timestamp, prediction, headDownScore);
        setState(next);
        if(!document.hidden)drawOverlay(canvasRef.current,data,extraction,next.status);
        const counted=next.status==='neutral'||isAlertPosture(next.status);
        const gap=lastMetric.current?data.timestamp-lastMetric.current:0;
        const dt=counted&&gap>0&&gap<=MAX_FRAME_GAP_MS?gap:0;lastMetric.current=counted?data.timestamp:0;
        if(counted)setStats(old=>({
          monitoredMs:old.monitoredMs+dt,
          forwardMs:old.forwardMs+(next.status==='forward'?dt:0),
          downMs:old.downMs+(next.status==='down'?dt:0),
          neutralMs:old.neutralMs+(next.status==='neutral'?dt:0),
          alerts:old.alerts+Number(next.alert),
        }));
        if(next.alert){
          log(POSTURE_REMINDER);
          if(document.hidden||!document.hasFocus()){
            const permission=readNotificationPermission();
            setNotificationPermission(permission);
            if(permission==='granted')void showPostureNotification(isCurrent).catch(()=>{
              if(isCurrent())setNotificationError('시스템 알림을 보내지 못했습니다. 브라우저나 운영체제의 알림 설정을 확인해 주세요.');
            });
          }
          if (soundEnabled.current && audio.current?.state === 'running') playReminder(audio.current);
        }
      };
      const pump=()=>{
        if(!isCurrent())return;
        raf.current=requestAnimationFrame(pump);
        const now=performance.now();
        if(document.hidden||busy||now-lastSent<FRAME_INTERVAL_MS||video.readyState<2||video.currentTime===lastVideoTime)return;
        busy=true;lastSent=now;lastVideoTime=video.currentTime;
        void createImageBitmap(video).then(bitmap=>{if(!isCurrent()){bitmap.close();return;}w.postMessage({type:'frame',bitmap,timestamp:now},[bitmap]);}).catch(()=>{busy=false;if(isCurrent())invalidate('카메라 프레임을 읽지 못했습니다.');});
      };
      trackInput.current=!!track&&startTrackInput(w,track,workerTrackProcessor);
      setBackgroundMode(trackInput.current?'worker':'foreground');
      if(!trackInput.current)raf.current=requestAnimationFrame(pump);
      if(readNotificationPermission()==='granted')void prepareNotifications();
    } catch (error) {
      fail(cameraError(error));
    } finally {
      clearTimeout(initTimer);
    }
  }, [selectedDevice, release, log, invalidate, engine, models]);
  const resetStats=useCallback(()=>{setStats(emptyStats());setRecent([]);},[]);
  const exportSession=useCallback(()=>download({
    schemaVersion:1,exportedAt:new Date().toISOString(),mode:'MLP-only',stats,events:recent,
  },`posture-session-${Date.now()}.json`),[stats,recent]);
  return {
    cameraStatus,error,modelStatus,state,videoRef,canvasRef,start,stop,
    devices,selectedDevice,setSelectedDevice,stats,recent,
    mirrored,setMirrored,overlay,setOverlay,sound,setSound:changeSound,
    notificationPermission,enableNotifications,notificationError,backgroundMode,resetStats,exportSession,
  };
}
function clearOverlay(canvas: HTMLCanvasElement | null) {
  if (canvas) canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
}

function playReminder(context: AudioContext) {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.connect(gain);
  gain.connect(context.destination);
  gain.gain.setValueAtTime(.08, context.currentTime);
  gain.gain.exponentialRampToValueAtTime(.001, context.currentTime + .5);
  oscillator.frequency.value = 660;
  oscillator.start();
  oscillator.stop(context.currentTime + .5);
  oscillator.onended = () => {
    oscillator.disconnect();
    gain.disconnect();
  };
}

function drawOverlay(canvas:HTMLCanvasElement|null,frame:TrackingFrame,extraction:FeatureExtraction,status:PostureStatus){
  if(!canvas)return;
  canvas.width=frame.width;canvas.height=frame.height;
  const ctx=canvas.getContext('2d');if(!ctx)return;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!extraction.valid||!extraction.points)return;
  const color = isAlertPosture(status) ? '#c6aaff' : '#ffffff';
  ctx.shadowColor = '#171717';
  ctx.shadowBlur = 3;
  ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=3;
  const points=extraction.points;
  const segments=points.segments??[[points.leftShoulder,points.rightShoulder],[points.leftEar,points.leftShoulder],[points.rightEar,points.rightShoulder],[points.nose,points.leftEar],[points.nose,points.rightEar]];
  for(const [a,b]of segments){
    ctx.beginPath();ctx.moveTo(a.x*canvas.width,a.y*canvas.height);ctx.lineTo(b.x*canvas.width,b.y*canvas.height);ctx.stroke();
  }
  for(const point of new Set(segments.flat())){ctx.beginPath();ctx.arc(point.x*canvas.width,point.y*canvas.height,5,0,Math.PI*2);ctx.fill();}
}
