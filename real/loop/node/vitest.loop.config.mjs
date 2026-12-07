// Runs real/loop/node/fleet.loop.ts against a robot-sim checkout with that checkout's own vitest (no dependency is added
// to bimanual-fold), in Node (not jsdom), as robot-sim's two-arm drill runs (vitest.drill.config.ts):
//   LOOP_RS=<robot-sim> <robot-sim>/node_modules/.bin/vitest run --config <this file>
// Only node builtins are imported here: the config is loaded from outside the checkout's node_modules.
import { fileURLToPath } from 'node:url'
import { dirname, join, resolve } from 'node:path'

const rs = process.env.LOOP_RS
if (!rs) throw new Error('set LOOP_RS to the robot-sim checkout')
const root = resolve(rs)
const here = dirname(fileURLToPath(import.meta.url))

export default {
  root,
  logLevel: 'warn',
  resolve: {
    alias: [
      { find: /^@rs\//, replacement: `${root}/` },
      { find: /^@robot-sim\/robot-sim-bridge$/, replacement: join(root, 'packages/robot-sim-bridge/src/index.ts') },
    ],
  },
  server: { fs: { allow: [root, here] } },
  test: {
    environment: 'node',
    globals: true,
    dir: here,
    include: ['**/*.loop.ts'],
    fileParallelism: false,
    watch: false,
    testTimeout: 4 * 3600 * 1000,
    hookTimeout: 60_000,
  },
}
