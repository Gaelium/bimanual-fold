"""A clip of one real-loop trial, rendered from its logs (decision 046): what the operator's screen would show.

    python -m real.loop.clip --run RUN_ID --case e2e-1 --name e4-loop-run [--clips media/clips]

Per frame (1280 x 720, 10 fps, real time): the camera service's latest observation (the replayed render; before the
first one, the Tier-1 start outline), the sim twin at that moment (models/rig-cloth from its joint log), and below
them each arm's state from its mock bridge's event log (torque on or off, the age of its last target write), the
loop's phase and step, and the trial's events (the injected fault, the fault reaching the loop, each torque-off, the
verdict), with the phase timeline and a cursor. Nothing is re-simulated: every pixel comes from the trial folder.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from real.loop import bridges as B  # noqa: E402
from real.loop.twin import TWIN_XML  # noqa: E402

W, H = 1280, 720
FPS = 10
PHASE_BGR = {"observe": (224, 125, 37), "plan": (48, 114, 244), "execute": (148, 184, 0), "barrier": (0, 166, 242)}
ARM_VIEW = ((0.0, 0.05, 0.22), 1.75, 90.0, -32.0)  # training/executor/run.py's front view


def _text(img, s, xy, scale=0.55, color=(25, 25, 25), thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def load(trial_dir: Path) -> dict:
    t = json.loads((trial_dir / "trial.json").read_text())
    tw = np.load(trial_dir / "twin_joints.npz")
    ev = {a: B.read_events(trial_dir / f"{a}-events.jsonl") for a in B.ARMS}
    obs = []  # (t, image path or array)
    cam = trial_dir / "camera" / t["case"]["name"]
    if (cam / "frames.jsonl").exists():
        frames = [json.loads(l) for l in (cam / "frames.jsonl").read_text().splitlines() if l.strip()]
        steps = [s for s in t["steps"] if (s.get("observe") or {}).get("t_observe")]
        for f, s in zip(frames, steps):
            obs.append((s["observe"]["t_observe"][1], cam / f["sbs"]))
    return {"trial": t, "twin": tw, "events": ev, "obs": obs}


def spans(trial: dict) -> list[tuple[str, int, float, float]]:
    out = []
    for s in trial["steps"]:
        ob = (s.get("observe") or {}).get("t_observe")
        if ob:
            out.append(("observe", s["step"], *ob))
        if s.get("t_policy") and s.get("t_plan"):
            out.append(("plan", s["step"], s["t_policy"][0], s["t_plan"][1]))
        if s.get("t_execute"):
            out.append(("execute", s["step"], *s["t_execute"]))
        for b in s.get("arrive_barriers") or []:  # inside the execute span
            if b.get("t"):
                out.append(("barrier", s["step"], *b["t"]))
        if s.get("t_barrier"):
            out.append(("barrier", s["step"], *s["t_barrier"]))
    return out


def torque_at(events: list[dict], t: float) -> bool:
    on = False
    for e in events:
        if float(e["t"]) > t:
            break
        if e.get("event") == "torque":
            on = bool(e.get("on"))
    return on


def last_write_age_ms(events: list[dict], t: float) -> float | None:
    w = B.last_write(events, before=t)
    return None if w is None else (t - w) * 1000.0


def render(trial_dir: Path, out: Path, small: Path | None = None, title: str = "") -> int:
    d = load(trial_dir)
    tr, tw, ev = d["trial"], d["twin"], d["events"]
    sp = spans(tr)
    t0 = (sp[0][2] if sp else float(tw["t_mono"][0])) - 1.0
    t1 = max(tr.get("t_end", t0 + 1), max((b for *_, b in sp), default=t0)) + 2.5
    m = mujoco.MjModel.from_xml_path(str(TWIN_XML))
    md = mujoco.MjData(m)
    r = mujoco.Renderer(m, 360, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = ARM_VIEW
    from tools import rig_model

    adr = np.r_[rig_model.joint_qpos_adr(m, "left_"), rig_model.joint_qpos_adr(m, "right_")]
    overlay = cv2.imread(str(trial_dir / "start_overlay.png"))
    img_cache: dict = {}
    marks = []
    if tr.get("t_injected"):
        c = tr["case"]
        marks.append((tr["t_injected"], f"injected: {c.get('kind') or 'camera kill'} on {c.get('arm') or 'the camera'}"))
    if tr.get("t_fault"):
        f = tr.get("fault") or {}
        marks.append((tr["t_fault"], f"fault reached the loop: {f.get('armId')} {f.get('kind')} ({f.get('reason', '')[:40]})"))
    for a, t in (tr.get("torque_off") or {}).items():
        if t is not None:
            marks.append((t, f"{a} arm torque off (mock log)"))
    marks.sort()
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    vs = cv2.VideoWriter(str(small), cv2.VideoWriter_fourcc(*"avc1"), FPS, (640, 360)) if small else None
    n = 0
    last = None
    for t in np.arange(t0, t1, 1.0 / FPS):
        frame = np.full((H, W, 3), 255, np.uint8)
        # camera
        src = None
        for ts, p in d["obs"]:
            if ts <= t:
                src = p
        if src is None:
            img = overlay
            cap = "camera: Tier-1 start outline on the first image"
        else:
            if src not in img_cache:
                sbs = cv2.imread(str(src))
                img_cache[src] = sbs[:, : sbs.shape[1] // 2]
            img = img_cache[src]
            cap = f"camera service observe (replayed render), frame {int(Path(src).stem)}"
        if img is not None:
            frame[0:360, 0:640] = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        # twin
        k = int(np.clip(np.searchsorted(tw["t_mono"], t), 0, len(tw["t_mono"]) - 1)) if len(tw["t_mono"]) else None
        if k is not None:
            md.qpos[adr] = tw["q"][k]
            mujoco.mj_forward(m, md)
            r.update_scene(md, cam)
            frame[0:360, 640:1280] = r.render()[:, :, ::-1]
        for x, c in ((0, cap), (640, "sim twin: the commands streamed to both arms")):  # captions on a dark strip
            cv2.rectangle(frame, (x, 334), (x + 639, 359), (25, 25, 25), -1)
            _text(frame, c, (x + 8, 352), 0.5, (255, 255, 255), 1)
        # status panel
        ph = next(((n_, s) for n_, s, a, b in reversed(sp) if a <= t <= b), None)  # an arrive barrier over its execute
        _text(frame, title or f"{tr['case']['name']}", (16, 392), 0.7, (25, 25, 25), 2)
        _text(frame, f"t = {t - t0 - 1.0:6.2f} s    {'step %d  %s' % (ph[1], ph[0]) if ph else ''}", (16, 422), 0.6)
        for i, a in enumerate(B.ARMS):
            on = torque_at(ev[a], t)
            age = last_write_age_ms(ev[a], t)
            col = (0, 138, 23) if on else (71, 70, 236)
            _text(frame, f"{a} arm (mock bridge): torque {'ON ' if on else 'OFF'}   last target write "
                         f"{'-' if age is None else '%.0f ms ago' % age}", (16, 456 + 28 * i), 0.6, col, 2)
        y = 526
        for tm, s in marks:
            if tm <= t:
                _text(frame, f"{tm - t0 - 1.0:6.2f} s  {s}", (16, y), 0.55)
                y += 22
        if t >= tr.get("t_end", t1):
            v = tr["verdict"]
            _text(frame, f"verdict: {v['reason']} after {v['steps']} step(s)", (760, 392), 0.7, (25, 25, 25), 2)
        # timeline strip
        x0, x1, yb = 16, W - 16, 690
        sx = (x1 - x0) / (t1 - t0)
        for n_, s, a, b in sp:
            cv2.rectangle(frame, (int(x0 + (a - t0) * sx), yb - 14), (max(int(x0 + (b - t0) * sx), int(x0 + (a - t0) * sx) + 1), yb),
                          PHASE_BGR[n_], -1)
        for tm, _ in marks:
            cv2.line(frame, (int(x0 + (tm - t0) * sx), yb - 20), (int(x0 + (tm - t0) * sx), yb + 4), (25, 25, 25), 1)
        cx = int(x0 + (t - t0) * sx)
        cv2.line(frame, (cx, yb - 24), (cx, yb + 8), (25, 25, 25), 2)
        lx = x0
        for n_, c in PHASE_BGR.items():
            cv2.rectangle(frame, (lx, yb + 12), (lx + 12, yb + 24), c, -1)
            _text(frame, n_, (lx + 16, yb + 23), 0.45)
            lx += 110
        vw.write(frame)
        if vs is not None:
            vs.write(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
        last = frame
        n += 1
    vw.release()
    if vs is not None:
        vs.release()
        cv2.imwrite(str(small.with_name(small.stem + "-final.png")), cv2.resize(last, (640, 360), interpolation=cv2.INTER_AREA))
    r.close()
    return n


def main(argv: list[str] | None = None) -> int:
    from training.cloth.fold_rate import raw_runs

    p = argparse.ArgumentParser(prog="python -m real.loop.clip")
    p.add_argument("--run", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--clips", default=None, help="also write a 640x360 copy and its final still here")
    a = p.parse_args(argv)
    d = raw_runs() / a.run / a.case
    out = raw_runs() / a.run / f"{a.name}.mp4"
    small = Path(a.clips) / f"{a.name}.mp4" if a.clips else None
    if small:
        small.parent.mkdir(parents=True, exist_ok=True)
    n = render(d, out, small, a.title)
    print(json.dumps({"frames": n, "raw": str(out), "clip": str(small) if small else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
