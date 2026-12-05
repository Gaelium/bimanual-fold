// Builds tools/flex_parity/grasps.ts against a robot-sim checkout with that checkout's own vite (no dependency is
// added to bimanual-fold). training/eval/flex_parity.py runs it as
//   FLEX_PARITY_RS=<robot-sim> FLEX_PARITY_OUT=<dir> <robot-sim>/node_modules/.bin/vite build --config <this file>
// The output is a Node script that imports @mujoco/mujoco from the checkout's node_modules by absolute path, as
// robot-sim's own headless build (vite.headless.config.ts) keeps it external.
import { fileURLToPath, pathToFileURL } from 'node:url'
import { dirname, join, resolve } from 'node:path'

const rs = process.env.FLEX_PARITY_RS
const out = process.env.FLEX_PARITY_OUT
if (!rs || !out) throw new Error('set FLEX_PARITY_RS (robot-sim checkout) and FLEX_PARITY_OUT (output folder)')
const here = dirname(fileURLToPath(import.meta.url))
const mujoco = pathToFileURL(join(resolve(rs), 'node_modules', '@mujoco', 'mujoco', 'mujoco.js')).href

export default {
  root: resolve(rs),
  logLevel: 'warn',
  publicDir: false,
  resolve: { alias: [{ find: /^@rs\//, replacement: `${resolve(rs)}/` }] },
  build: {
    ssr: join(here, 'grasps.ts'),
    outDir: resolve(out),
    emptyOutDir: true,
    target: 'node20',
    sourcemap: false,
    rollupOptions: {
      external: ['@mujoco/mujoco', 'webgpu'],
      output: { entryFileNames: 'grasps.mjs', paths: { '@mujoco/mujoco': mujoco } },
    },
  },
}
