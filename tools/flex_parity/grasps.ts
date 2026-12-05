/**
 * Which vertices Simulo's grasps hold, per close (Gate B parity, bimanual-fold decision 040; diagnostic only).
 *
 * robot-sim's `flex-run` records how many vertices each grasp holds, not which. This tool runs ONE floating-gripper
 * episode exactly as `flex-run`'s floating path does (robot-sim `training/cloth-headless/src/flexRun/run.ts`
 * `runFlexJob`: the same bundle reader, `loadFloatingScene` at the same VFS path, `runFlexEpisode` with no periodic
 * frames), on robot-sim's own modules at the pinned commit, and records the vertex ids each `grasp.close` returns. It
 * edits nothing in robot-sim: the hook is an instance property on this episode's grasp object, which calls the
 * original method and copies its result. The harness (training/eval/flex_parity.py) checks that the `final.f64` this
 * tool writes is byte-identical to `flex-run`'s for the same job, so the ids belong to the episode that was scored.
 *
 * Built by training/eval/flex_parity.py with the robot-sim checkout's own vite (tools/flex_parity/vite.config.mjs),
 * then run as: node grasps.mjs BUNDLE_DIR ACTIONS_JSON OUT_DIR
 * Writes OUT_DIR/final.f64 (N x 3 float64 LE) and OUT_DIR/grasps.json.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { MuJoCoEngine } from '@rs/packages/mujoco-web-loader/src/index'
import { parseFlexActions } from '@rs/src/physics/flex/flexActions'
import { runFlexEpisode } from '@rs/src/physics/flex/flexEpisode'
import { loadFloatingScene } from '@rs/src/physics/flex/flexScene'
import { readFlexBundleDir } from '@rs/training/cloth-headless/src/flexRun/bundleFs'
import { initMujocoNode } from '@rs/training/cloth-headless/src/mujocoNode'

interface CloseEvent {
  readonly gripper: string
  readonly time: number
  readonly held: number[]
}

async function main(): Promise<number> {
  const [bundleDir, actionsPath, outDir] = process.argv.slice(2)
  if (!bundleDir || !actionsPath || !outDir) {
    console.error('usage: node grasps.mjs BUNDLE_DIR ACTIONS_JSON OUT_DIR')
    return 35
  }
  const disk = readFlexBundleDir(bundleDir)
  if (!disk.ok) throw new Error(disk.error)
  const { bundle } = disk.value
  const acts = parseFlexActions(JSON.parse(readFileSync(actionsPath, 'utf8')), bundle.garment.nVertices)
  if (!acts.ok) throw new Error(`actions: ${acts.error}`)
  if (acts.value.mode !== 'floating') throw new Error('actions are not floating fold steps')
  const handle = await initMujocoNode()
  const engine = new MuJoCoEngine(handle.mj)
  try {
    engine.ensureVFSDir('/flex-run')
    const loaded = loadFloatingScene(engine, handle.mj, bundle, disk.value.floatingXml, '/flex-run/floating.xml')
    if (!loaded.ok) throw new Error(loaded.error)
    const { scene } = loaded.value
    const grasp = scene.grasp
    const close = grasp.close.bind(grasp)
    const events: CloseEvent[] = []
    // observe only: the original close runs unchanged and its attachment is returned as is
    grasp.close = (data, gripper, positions, tcp, outcome) => {
      const att = close(data, gripper, positions, tcp, outcome)
      events.push({ gripper, time: data.time, held: Array.from(att.vertices) })
      return att
    }
    const r = runFlexEpisode(scene, acts.value.steps, 0, 0)
    if (!r.ok) throw new Error(r.error)
    const final = Float64Array.from(scene.positions())
    mkdirSync(outDir, { recursive: true })
    writeFileSync(join(outDir, 'final.f64'), Buffer.from(final.buffer, final.byteOffset, final.byteLength))
    const steps = r.value.steps.map((s) => ({ step: s.step, ok: s.ok, held: s.held }))
    writeFileSync(join(outDir, 'grasps.json'), `${JSON.stringify({ ok: r.value.ok, closes: events, steps })}\n`)
    return 0
  } finally {
    engine.dispose()
  }
}

main().then(
  (code) => process.exit(code),
  (e: unknown) => {
    console.error(e instanceof Error ? e.message : String(e))
    process.exit(1)
  },
)
