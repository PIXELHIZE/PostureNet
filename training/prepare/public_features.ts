import { createReadStream, createWriteStream } from 'node:fs';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { extractFeatures, type PostureView, type TrackingFrame } from '../../src/posture/features';

type SourceRow = {
  id: string;
  group: string;
  label: 'neutral' | 'forward' | 'sleep';
  view: PostureView;
  frame?: TrackingFrame;
  error?: string;
};

async function main() {
  const [inputPath, outputPath] = process.argv.slice(2);
  if (!inputPath || !outputPath) throw Error('Usage: tsx training/prepare/public_features.ts landmarks.jsonl features.jsonl');
  const input = createInterface({ input: createReadStream(inputPath), crlfDelay: Infinity });
  const output = createWriteStream(outputPath);
  const counts: Record<string, number> = {};

  for await (const line of input) {
    if (!line.trim()) continue;
    const { frame, error, view: sourceView, ...row } = JSON.parse(line) as SourceRow;
    const extraction = frame && extractFeatures(frame);
    let outcome = 'accepted';
    if (!extraction?.valid || !extraction.view) outcome = error ?? extraction?.reason ?? 'invalid';
    else if ((sourceView === 'front') !== (extraction.view === 'front')) outcome = 'camera view mismatch';
    else {
      const result = { ...row, sourceView, view: extraction.view, features: extraction.features };
      if (!output.write(JSON.stringify(result) + '\n')) await once(output, 'drain');
    }
    const key = `${row.label}/${sourceView}/${outcome}`;
    counts[key] = (counts[key] ?? 0) + 1;
  }
  output.end();
  await once(output, 'finish');
  console.log(JSON.stringify(counts, null, 2));
}

void main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
