import { createReadStream, createWriteStream } from 'node:fs';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { faceTiltFeatures, poseTiltFeatures } from '../../src/posture/headTilt';
import type { TrackingFrame } from '../../src/posture/features';

type Row = {
  id: string;
  group: string;
  verticalAngle?: number;
  horizontalAngle?: number;
  frame?: TrackingFrame;
};

async function main() {
  const [source, destination] = process.argv.slice(2);
  if (!source || !destination) throw new Error('Usage: tsx training/prepare/head_tilt_features.ts landmarks.jsonl features.jsonl');
  const input = createInterface({ input: createReadStream(source), crlfDelay: Infinity });
  const output = createWriteStream(destination);
  for await (const line of input) {
    if (!line.trim()) continue;
    const { frame, ...row } = JSON.parse(line) as Row;
    const face = frame ? faceTiltFeatures(frame) : null;
    const pose = frame ? poseTiltFeatures(frame) : null;
    if (!output.write(JSON.stringify({ ...row, face, pose }) + '\n')) await once(output, 'drain');
  }
  const finished = once(output, 'finish');
  output.end();
  await finished;
}

void main().catch(error => { console.error(error); process.exitCode = 1; });
