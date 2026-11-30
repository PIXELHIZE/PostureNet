import { mkdir, copyFile, readdir, readFile, writeFile, rm } from 'node:fs/promises';
import { createHash } from 'node:crypto';
const models = [
  ['pose_landmarker_full.task','https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'],
  ['face_landmarker.task','https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'],
];
await mkdir('public/vendor/mediapipe',{recursive:true});
await mkdir('public/vendor/onnx',{recursive:true});
await mkdir('public/models',{recursive:true});
for (const f of await readdir('node_modules/@mediapipe/tasks-vision/wasm')) {
  if (/\.(wasm|js)$/.test(f)) await copyFile(`node_modules/@mediapipe/tasks-vision/wasm/${f}`,`public/vendor/mediapipe/${f}`);
}
const ortAssets=['ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'];
for(const f of await readdir('public/vendor/onnx')) {
  if(/^ort-wasm.*\.(mjs|wasm)$/.test(f)&&!ortAssets.includes(f))await rm(`public/vendor/onnx/${f}`);
}
for (const f of ortAssets) {
  await copyFile(`node_modules/onnxruntime-web/dist/${f}`,`public/vendor/onnx/${f}`);
}
const manifest = [];
for (const [name, url] of models) {
  const path = `public/models/${name}`;
  let bytes = await readFile(path).catch(error => {
    if (error.code !== 'ENOENT') throw error;
  });
  if (bytes && bytes.length > 100_000) {
    console.log(`${name}: already available`);
  } else {
    console.log(`Downloading ${name} from Google MediaPipe…`);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
    bytes = Buffer.from(await response.arrayBuffer());
    await writeFile(path, bytes);
  }
  manifest.push({ name, url, sha256: createHash('sha256').update(bytes).digest('hex'), bytes: bytes.length });
}
await writeFile('public/models/download-manifest.json', JSON.stringify(manifest, null, 2) + '\n');
console.log('Local model assets ready. Camera frames stay in the browser.');
