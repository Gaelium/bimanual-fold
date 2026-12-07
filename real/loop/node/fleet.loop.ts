/**
 * The two-arm side of bimanual-fold's Phase E real loop (spec 9 E4; decision 046): Simulo's own real-robot stack
 * (robot-sim `src/store/realRobotFleet.ts`'s `realArmsLoop`, the per-arm `realRobotStore`s with their mirror and group
 * watch, `simulationStore` as the twin's pose, the bridge package's `BridgeTransport` and `waitForReadback`) loaded from
 * a clean robot-sim checkout at bimanual-fold's lock pin and driven by the Python loop (`real/loop/fleet.py`) over one
 * loopback TCP connection. Nothing in robot-sim is changed or copied: this file only calls its exported functions, as
 * robot-sim's two-arm drill (`src/store/realRobotFleet.drill.ts`) does.
 *
 * Run by real/loop/fleet.py as
 *   LOOP_RS=<robot-sim> LOOP_CONTROL_PORT=<port> LOOP_CONTROL_TOKEN=<token> \
 *     <robot-sim>/node_modules/.bin/vitest run --config real/loop/node/vitest.loop.config.mjs
 * (vitest only as robot-sim's module loader, in Node as the drill runs: the stores and the bridge client are TypeScript
 * that robot-sim's own vite toolchain transforms; the single "test" below is the runner's lifetime).
 *
 * Control protocol (JSON lines, both ways; the Python side listens on 127.0.0.1, port >= 5300):
 * - first line from here: {"op": "hello", "token": <LOOP_CONTROL_TOKEN>}; the Python side closes on a wrong token.
 * - requests from Python: {"id": n, "op": ...}; each is answered by {"id": n, "ok": true, ...} or
 *   {"id": n, "ok": false, "error": "..."}, except "pose", which is not answered (the twin streams it at 100 Hz).
 *   ops: setup {arms: [{id, name, profile, pairingCode, port}]} (port must be "mock": the design phase runs mock
 *   arms only, and the Python side checks the same value), connect, mirror, pose {q: {<arm>: number[7]}, t},
 *   barrier {toleranceRad, timeoutMs, pollMs}, feedback, state, stop, estop {reason}, inject {kind: "disconnect" |
 *   "deadman", arm}, exit.
 * - pushed events: {"event": "fault", armId, kind, reason}, {"event": "arm", armId, status, mirroring,
 *   torqueEnabled, safetyTripped, error} on every change of those, {"event": "barrier_started"}.
 *
 * Fault injection that is the page's own (as the drill's): "disconnect" cuts this page's socket to one arm's bridge
 * (the bridge sees the connection drop); "deadman" stops one arm's mirror with its torque on (its targets stop, its
 * bridge's dead-man trips). Faults in the bridge or the bus (thermal, overload, buserror, hang, kill, freeze) are
 * injected by the Python side (the mock's fault file, signals).
 */

import { connect as tcpConnect, type Socket } from 'node:net'

import { BridgeTransport, RealRobotClient, type WebSocketLike } from '@robot-sim/robot-sim-bridge'
import { __setRealRobotClientFactory, useRealRobotStore } from '@rs/src/store/realRobotStore'
import {
  connectAllArms,
  getRealRobotStore,
  mirrorAllArms,
  realArmsLoop,
  stopAllArms,
  syncRealRobotFleet,
  useRealRobotFleetStore,
} from '@rs/src/store/realRobotFleet'
import { useSimulationStore } from '@rs/src/store/simulationStore'
import type { RobotServoProfile } from '@rs/src/types/robotProfile'
import type { SimState } from '@rs/src/types/simulation'

const PORT = Number(process.env.LOOP_CONTROL_PORT ?? '0')
const TOKEN = process.env.LOOP_CONTROL_TOKEN ?? ''
const JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_yaw_joint', 'wrist_roll', 'gripper']

const WS_OPEN = 1
const WS_CLOSED = 3

/** A socket the loop can cut, in front of the real one (the drill's DrillSocket). */
class CuttableSocket implements WebSocketLike {
  private readonly inner: WebSocket
  private severed = false

  constructor(url: string) {
    this.inner = new WebSocket(url)
  }

  get readyState(): number {
    return this.severed && this.inner.readyState !== WS_CLOSED ? WS_OPEN : this.inner.readyState
  }
  get onopen(): ((ev: Event) => void) | null { return this.inner.onopen }
  set onopen(h: ((ev: Event) => void) | null) { this.inner.onopen = h }
  get onclose(): ((ev: CloseEvent) => void) | null { return this.inner.onclose }
  set onclose(h: ((ev: CloseEvent) => void) | null) { this.inner.onclose = h }
  get onerror(): ((ev: Event) => void) | null { return this.inner.onerror }
  set onerror(h: ((ev: Event) => void) | null) { this.inner.onerror = h }
  get onmessage(): ((ev: MessageEvent) => void) | null { return this.inner.onmessage }
  set onmessage(h: ((ev: MessageEvent) => void) | null) { this.inner.onmessage = h }

  send(data: string): void {
    if (this.severed) return
    this.inner.send(data)
  }

  close(): void {
    this.inner.close()
  }

  cut(): void {
    this.severed = true
    this.inner.close()
  }
}

interface ArmSetup {
  readonly id: string
  readonly name: string
  readonly profile: RobotServoProfile
  readonly pairingCode: string
  readonly port: string
}

type Msg = Record<string, unknown> & { id?: number; op?: string }

it('serves the real loop', async () => {
  if (!PORT || !TOKEN) throw new Error('set LOOP_CONTROL_PORT and LOOP_CONTROL_TOKEN')
  const sockets = new Map<string, CuttableSocket>()
  let armIds: string[] = []
  __setRealRobotClientFactory((p, pairingCode, context) => {
    const key = context.robotId ?? armIds[0] ?? 'primary'
    return new RealRobotClient(p, new BridgeTransport({
      url: p.connection?.bridgeUrl ?? '',
      token: pairingCode,
      socketFactory: (u) => {
        const s = new CuttableSocket(u)
        sockets.set(key, s)
        return s
      },
    }))
  })

  const sock: Socket = tcpConnect({ host: '127.0.0.1', port: PORT })
  sock.setNoDelay(true)
  await new Promise<void>((resolve, reject) => {
    sock.once('connect', () => resolve())
    sock.once('error', reject)
  })
  const send = (obj: unknown): void => {
    if (!sock.destroyed) sock.write(`${JSON.stringify(obj)}\n`)
  }
  send({ op: 'hello', token: TOKEN })

  const unsubs: (() => void)[] = []
  unsubs.push(realArmsLoop.onFault((f) => send({ event: 'fault', armId: f.armId, kind: f.kind, reason: f.reason })))

  const armState = (id: string): Record<string, unknown> => {
    const s = getRealRobotStore(id)?.getState()
    return s
      ? { armId: id, status: s.status, mirroring: s.mirroring, torqueEnabled: s.torqueEnabled,
        safetyTripped: s.safetyTripped, error: s.error }
      : { armId: id, status: 'missing' }
  }
  const watchArms = (): void => {
    for (const id of armIds) {
      const store = getRealRobotStore(id)
      if (!store) continue
      unsubs.push(store.subscribe((s, prev) => {
        if (s.status !== prev.status || s.mirroring !== prev.mirroring || s.torqueEnabled !== prev.torqueEnabled ||
          s.safetyTripped !== prev.safetyTripped || s.error !== prev.error) {
          send({ event: 'arm', ...armState(id) })
        }
      }))
    }
  }
  const state = (): Record<string, unknown> => {
    const fleet = useRealRobotFleetStore.getState()
    return { arms: armIds.map(armState), fault: fleet.fault, fleetError: fleet.error }
  }

  const setPose = (q: Record<string, number[]>, t: number): void => {
    const joints = armIds.flatMap((arm, a) =>
      JOINTS.map((j, i) => ({ id: a * JOINTS.length + i, name: `${arm}_${j}`, type: i === 6 ? 'slide' : 'hinge',
        qpos: [q[arm]?.[i] ?? NaN], qvel: [0], ctrl: 0 })),
    )
    useSimulationStore.setState({
      simState: { time: t, wallTime: 0, timestep: 0.002, paused: false, bodies: [], sensors: [], contacts: [], joints } as unknown as SimState,
    })
  }

  const handle = async (msg: Msg): Promise<Record<string, unknown> | null> => {
    switch (msg.op) {
      case 'setup': {
        const arms = msg.arms as ArmSetup[]
        for (const a of arms) {
          // mock arms only (real/loop/safety.py checks the same value before sending it); refused before any store
          if (a.port !== 'mock') throw new Error(`arm ${a.id}: port ${JSON.stringify(a.port)} is not 'mock'`)
        }
        armIds = arms.map((a) => a.id)
        useSimulationStore.setState({ scene: { sceneId: 'bimanual-fold-real-loop', robotIds: armIds, primaryRobotId: armIds[0] } as unknown as never })
        useRealRobotStore.getState().setProfile(arms[0].profile)
        syncRealRobotFleet(arms.map((a) => ({ id: a.id, name: a.name, servoProfile: a.profile })))
        for (const a of arms) {
          const store = getRealRobotStore(a.id)
          if (!store) throw new Error(`no store for ${a.id}`)
          store.getState().setPairingCode(a.pairingCode)
          store.getState().setPort(a.port)
        }
        watchArms()
        return state()
      }
      case 'connect':
        await connectAllArms()
        return state()
      case 'mirror':
        await mirrorAllArms(true)
        return state()
      case 'pose':
        setPose(msg.q as Record<string, number[]>, Number(msg.t ?? 0))
        return null
      case 'barrier': {
        send({ event: 'barrier_started' })
        const r = await realArmsLoop.waitForReadback({
          toleranceRad: msg.toleranceRad as number | number[],
          timeoutMs: Number(msg.timeoutMs),
          pollMs: Number(msg.pollMs),
        })
        return { result: r }
      }
      case 'feedback': {
        const out: Record<string, unknown> = {}
        await Promise.all(armIds.map(async (id) => {
          const store = getRealRobotStore(id)
          if (!store) return
          const before = store.getState().liveReadings
          await store.getState().refreshState()
          const s = store.getState()
          out[id] = { readings: s.liveReadings, radians: s.liveRadians, fresh: s.liveReadings !== before, error: s.error }
        }))
        return { arms: out }
      }
      case 'state':
        return state()
      case 'stop':
        await stopAllArms()
        return state()
      case 'estop': {
        const report = await realArmsLoop.estopAll(String(msg.reason ?? 'real loop stop'))
        return { report, ...state() }
      }
      case 'inject': {
        const arm = String(msg.arm)
        if (msg.kind === 'disconnect') {
          const s = sockets.get(arm)
          if (!s) throw new Error(`no socket for ${arm}`)
          s.cut()
        } else if (msg.kind === 'deadman') {
          getRealRobotStore(arm)?.getState().stopMirror()
        } else {
          throw new Error(`the page cannot inject ${String(msg.kind)}`)
        }
        return state()
      }
      default:
        throw new Error(`unknown op ${String(msg.op)}`)
    }
  }

  await new Promise<void>((resolve) => {
    let buf = ''
    let exiting = false
    const finish = async (): Promise<void> => {
      if (exiting) return
      exiting = true
      for (const u of unsubs) u()
      syncRealRobotFleet([])
      try {
        await useRealRobotStore.getState().disconnect()
      } catch {
        /* closing anyway */
      }
      useSimulationStore.setState({ scene: null, simState: null })
      __setRealRobotClientFactory(null)
      sock.end()
      resolve()
    }
    sock.on('data', (chunk: Buffer) => {
      buf += chunk.toString('utf8')
      for (;;) {
        const nl = buf.indexOf('\n')
        if (nl < 0) break
        const line = buf.slice(0, nl)
        buf = buf.slice(nl + 1)
        if (!line.trim()) continue
        const msg = JSON.parse(line) as Msg
        if (msg.op === 'exit') {
          send({ id: msg.id, ok: true })
          void finish()
          return
        }
        handle(msg).then(
          (reply) => { if (reply !== null) send({ id: msg.id, ok: true, ...reply }) },
          (err: unknown) => send({ id: msg.id, ok: false, error: err instanceof Error ? err.message : String(err) }),
        )
      }
    })
    sock.on('close', () => void finish())
    sock.on('error', () => void finish())
  })
})
