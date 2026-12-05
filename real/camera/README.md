# real/camera: E1's local camera service

Spec 9 E1, last bullet: "Ship it as a local camera service in `bimanual-fold/real/` with the bridge's loopback, pairing
and origin rules." Decision 034's addendum records the choices; [PROTOCOL.md](PROTOCOL.md) is the wire format.

```
source (UVC: ZED Mini side-by-side over OpenCV/AVFoundation | replay: a recording, step or realtime)
  -> split left/right -> rectify with the unit's factory .conf (decision 034's parser; identity for rendered pairs)
  -> cloth mask in the rectified left image (background subtraction live; the render's mask in a replay)
  -> decision 034's frozen DepthPipeline (SGBM FROZEN, depth, heights, the observation grid)
  -> loopback WebSocket: JSON control frames, binary observation frames (grid, height map, depth, images)
  -> optional recorder: raw side-by-side frames (PNG, lossless), masks, grids (the trial log; spec 9 E4)
```

## Run it

Replay (the design phase, and the Phase E readiness gate's "replayed stream of rendered stereo frames"):

```sh
# decision 034's rendered pairs of seed 20600 (its evaluation run's stored arrays), once:
python -m real.camera from-e1 --seed 20600 --out ../bimanual-fold-raw/recordings/e1-eval-20600
python -m real.camera serve --source replay --recording ../bimanual-fold-raw/recordings/e1-eval-20600 [--loop]
```

Live ZED Mini (hardware phase only, with the unit's factory file and E3's camera pose):

```sh
python -m real.camera serve --source uvc --device <index> --calibration SN<serial>.conf \
    --camera-json <E3 out dir>/camera.json --record-root ../bimanual-fold-raw/trials
```

There is no default device index (a MacBook's built-in camera is usually 0); a device that does not deliver the ZED
Mini's side-by-side size for the mode (4416 × 1242 at HD2K) is refused with `camera_mode`. The service prints a
pairing code; the client (`real/camera/client.py`, or Simulo later) presents it as its first frame.

From Python:

```python
from real.camera.client import CameraClient
with CameraClient("ws://127.0.0.1:5310", token) as cam:
    cam.request("set_background", frames=3)      # live: the empty table, before the shirt goes down
    obs = cam.observe(["grid"])                   # obs.arrays["grid"]: (2, 136, 168) float32 [mask, height m]
    cam.request("record_start", trial="R1-01")    # every observe from now on is logged (subscriptions never are)
```

## Rules it keeps

- Loopback only (127.0.0.1, ::1, localhost; anything else is refused before binding); default port 5310; ports 5173,
  5174 and 5183 are never bound.
- Origin allowlist at the handshake (default `https://simulo.dev`; `--allow-origin`, `--allow-dev-origins`), HTTP 403
  otherwise; a client without an Origin is a script and still pairs.
- Pairing code (32 hex, new each start) as the first frame, one attempt, 5 s, close 4401; printed once on the
  terminal at start, as the bridge does, and never written to a recording or sent in a reply.
- Protocol version 1 in the auth reply and every binary header; the client refuses an older service.
- One processing thread for all clients; a subscription sends its next frame only after the previous one is written;
  every buffer is sized by the capture mode or the grid; the recorder stops at `--record-max-frames` (2000) or
  `--record-max-gib` (4 GiB of frame files; a frame is written only if all of it fits).
- A trial log holds the frames of `observe` requests (each line names its `reqId`) and, with `rawFps`, a raw stream
  that ends with its recording; subscription frames (a preview) are never recorded. When the recorder stops by itself
  (a bound, a failed write) every paired client gets `recording_stopped`.
- A trial log keeps the empty-table reference it started with (`background.png`; `set_background` is refused while
  recording), so `serve --source replay --recording <trial>` rebuilds its masks and grids. A realtime replay plays a
  log in recorded-time order (`t_s`), a step replay in file order; on a step replay a subscription takes frames from
  the same cursor as `observe`, so do not preview it while a policy observes.

## Tests

`tests/test_camera_wire.py`, `test_camera_sources.py` (UVC against a fake device: missing, wrong mode, unplugged and
replugged, a stalled read; replay determinism, seek, loop, realtime), `test_camera_service.py` (loopback bind, Origin,
pairing, version, observations, typed errors, subscriptions, replay determinism across services, the recorder),
`test_camera_masks_recording.py`, `test_camera_trial_logs.py` (what a trial log holds: a raw stream bound to its
recording, no subscription frames, each line's request; small request rules), `test_camera_recorder_failures.py` (a
failed write is pushed as `recording_stopped` and the observation is still answered), `test_camera_cli.py` (a live
trial log recorded through the command line reads back and replays), `test_camera_replay_order.py` (a realtime replay
follows `t_s` where frames.jsonl does not), `test_camera_trial_log_details.py` (`fresh` is a boolean, the exact byte
bound, a trial log's own empty-table reference). Heavy, under `.agent/bin/heavylock`:
`test_camera_latency.py` (HD2K round trip) and `test_camera_e1_replay.py` (the replay of decision 034's renders gives
its evaluation run's grids; skipped without the raw run folder). The registered latency run is
`python -m real.camera.bench`.

## Not verified (until the hardware phase)

- That AVFoundation gives the ZED Mini's 4416 × 1242 side-by-side mode at 15 fps on the Mac, which index the camera
  gets, how a read behaves when the cable is pulled, and the capture-to-host delay (the frame's time is taken when the
  read returns).
- The camera's serial cannot be read over UVC by OpenCV: the operator checks that the `.conf`'s serial is the unit's.
- Background subtraction's thresholds (`masks.DEFAULTS`) are design values: shadows, auto exposure and a shirt close
  to the table's colour are untested.
- Simulo's real-camera observation source is robot-sim work, not built here; PROTOCOL.md is its contract.
