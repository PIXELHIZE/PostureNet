import { build } from 'esbuild';
await build({entryPoints:['src/camera/vision.worker.ts'],bundle:true,format:'iife',platform:'browser',target:'es2022',outfile:'public/vision-worker.js',minify:true,logLevel:'warning'});
