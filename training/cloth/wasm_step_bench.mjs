// Gate B browser bound (decision 029): time mj_step of an exported flex scene on the npm @mujoco/mujoco WASM engine that
// Simulo's worker runs, under Node, from given states. Called by training/cloth/gate_b_browser.py.
//
//   node wasm_step_bench.mjs <job.json>
//
// job.json: {"mujoco_dir": the @mujoco/mujoco package directory (robot-sim's node_modules), "xml": model XML path,
//            "flex_bending": float64 little-endian file with the compiled model's repaired flex_bending (or null),
//            "states": float64 little-endian file, one row per state: time, qpos, qvel, qacc_warmstart, mocap_pos, mocap_quat,
//            "n_states": rows, "steps": mj_step calls per repetition, "reps": repetitions per state (each from the
//            state itself, so the two engines time the same contacts), "disable_autoreset": true}
// Prints one JSON object on stdout. Every buffer is sized by the model and the job, never by the simulated state.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { performance } from 'node:perf_hooks'

function f64(path) {
  const b = readFileSync(path)
  return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
}

const job = JSON.parse(readFileSync(process.argv[2], 'utf8'))
const pkg = JSON.parse(readFileSync(join(job.mujoco_dir, 'package.json'), 'utf8'))
const mod = await import(pathToFileURL(join(job.mujoco_dir, 'mujoco.js')).href)
let aborted = null
const mj = await mod.default({
  print: () => {},
  printErr: (t) => console.error(`[mujoco:stderr] ${t}`),
  onAbort: (what) => { aborted = String(what) },
})
const t0 = performance.now()
const model = mj.MjModel.from_xml_string(readFileSync(job.xml, 'utf8'))
const compileMs = performance.now() - t0
if (job.flex_bending) {
  const b = f64(job.flex_bending)
  if (model.flex_bending.length !== b.length) throw new Error(`flex_bending ${model.flex_bending.length} != ${b.length}`)
  model.flex_bending.set(b)
}
if (job.disable_autoreset) model.opt.disableflags = model.opt.disableflags | 65536 // mjDSBL_AUTORESET
const data = new mj.MjData(model)
const nq = model.nq, nv = model.nv, nm = model.nmocap
const row = 1 + nq + 2 * nv + 3 * nm + 4 * nm
const states = f64(job.states)
if (states.length !== row * job.n_states) throw new Error(`states ${states.length} != ${row} x ${job.n_states}`)
const out = []
const reps = job.reps || 1
const q = () => data.qpos
for (let k = 0; k < job.n_states; k++) {
  let ms = 0, nconFirst = -1, nconEnd = -1, iters = 0
  for (let r = 0; r < reps; r++) {
    let o = k * row
    data.time = states[o]; o += 1
    data.qpos.set(states.subarray(o, o + nq)); o += nq
    data.qvel.set(states.subarray(o, o + nv)); o += nv
    data.qacc_warmstart.set(states.subarray(o, o + nv)); o += nv
    data.mocap_pos.set(states.subarray(o, o + 3 * nm)); o += 3 * nm
    data.mocap_quat.set(states.subarray(o, o + 4 * nm)); o += 4 * nm
    data.eq_active.fill(0)
    mj.mj_forward(model, data)
    const s0 = performance.now()
    for (let i = 0; i < job.steps; i++) {
      mj.mj_step(model, data)
      if (r === 0 && i === 0) { nconFirst = data.ncon; iters = data.solver_niter[0] }
    }
    ms += performance.now() - s0
    nconEnd = data.ncon
    if (aborted) break
  }
  let finite = true
  const x = q()
  for (let i = 0; i < nq; i++) if (!Number.isFinite(x[i])) { finite = false; break }
  out.push({ ms_per_step: ms / (reps * job.steps), ncon_first: nconFirst, solver_niter_first: iters, ncon_end: nconEnd, finite })
  if (aborted) break
}
console.log(JSON.stringify({
  package: pkg.name, package_version: pkg.version, node: process.version, aborted,
  compile_ms: compileMs, timestep: model.opt.timestep, steps: job.steps, reps,
  sizes: { nq, nv, nbody: model.nbody, ngeom: model.ngeom, nflex: model.nflex, neq: model.neq, nmocap: nm },
  states: out,
}))
