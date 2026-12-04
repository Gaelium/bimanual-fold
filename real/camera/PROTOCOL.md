# Camera service wire protocol v1

The local camera service (`python -m real.camera serve`, decision 034's addendum) serves the ZED Mini's frames, height
maps and the observation grid over a WebSocket on loopback. This document is the contract for any client: the Python
client here (`real/camera/client.py`), the trial runner, and Simulo's future generic real-camera observation source
(spec 9 E1: "Simulo gets a generic real-camera observation source on the `robot-sim` branch"; robot-sim work, not built
here). The service code is the reference: `real/camera/service.py` and `real/camera/wire.py`.

It follows robot-sim's bridge protocol v3 (`packages/robot-sim-bridge/docs/protocol.md`) wherever the two overlap:
JSON text frames correlated by `reqId`, `{ok: false, error}` errors, the Origin allowlist, the pairing code as the
first frame with close code 4401, and a protocol version the client checks. It adds binary frames for arrays.

## Transport and who may connect

- **URL:** `ws://127.0.0.1:5310` by default. The service binds loopback addresses only (`127.0.0.1`, `::1`,
  `localhost`); any other address is refused before binding. Ports 5173, 5174 and 5183 are never bound.
- **Origin allowlist, at the handshake.** A handshake whose `Origin` is not on the list gets HTTP 403. Default list:
  `https://simulo.dev`. `--allow-origin ORIGIN` adds one (`scheme://host[:port]`); `--allow-dev-origins` adds
  `http://localhost:5173` and `http://127.0.0.1:5173`. A client that sends no `Origin` is not a browser and passes this
  check; it still has to pair.
- **Pairing code, as the first frame.** 32 hex characters, new on every start, printed in the service's terminal. The
  first frame on every connection must be

  ```json
  { "reqId": 1, "op": "auth", "token": "<the pairing code>" }
  ```

  - Match: `{ reqId, ok: true, service: { name: "bimanual-fold-camera", version, protocolVersion } }`.
  - Anything else (wrong or missing token, another op, not JSON): `{ reqId, ok: false, code: "pairing_failed", error }`,
    then the socket is closed with code **4401**. One attempt per connection.
  - No frame within 5 s: closed with 4401.

  The code is a secret between the service's terminal and the client: hold it in memory only, never log it, never store
  it in a project. The service never sends it back (not in `info`, not in recordings).
- **Message size.** Requests are at most 64 KiB. Replies can be large (a full HD2K side-by-side frame is 16.5 MB); a
  client sets its own limit (the Python client: 64 MiB).
- No compression is negotiated (images of a textured scene barely compress, and deflate would add latency).

## Version handshake

`PROTOCOL_VERSION = 1`. It is in the `auth` reply (`service.protocolVersion`) and in every binary header
(`protocolVersion`). **A client refuses a service whose version is older than its own**, as Simulo's bridge client
does. Bump it only when an older peer would misread a message (a changed unit, layout or meaning); adding an op or an
`include` name is not a bump.

## Requests (client → service), JSON text frames

| `op` | Fields | Reply |
| --- | --- | --- |
| `auth` | `token` (first frame only) | `{ service: {name, version, protocolVersion} }` |
| `info` | — | `{ service, source, camera, pose_source, recording, record_root_set }` |
| `observe` | `include` (list, default `["grid"]`), `scale` (1, 2, 4, 8; default 1), `imageEncoding` (`raw`, `jpeg`, `png`; default `raw`), `fresh` (default `true`) | one **binary** observation frame, or a JSON error |
| `subscribe` | as `observe`, plus `maxFps` (0 < fps ≤ 15; default 5) | ack; then binary observation frames with `subscription: true` and `reqId: null` |
| `unsubscribe` | — | ack |
| `set_background` | `frames` (1..9, default 3) | `{ mask }`: the next `frames` frames' rectified left images (per-pixel median) become background subtraction's empty-table reference |
| `replay_seek` | `index` | `{ source }` (replay only) |
| `record_start` | `trial` (1–64 of `A-Z a-z 0-9 . _ -`, starting with a letter or digit), `rawFps` (0..15; default 0) | `{ recording: {trial, rawFps, max_frames, max_bytes} }` |
| `record_stop` | — | `{ recording: {trial, frames, bytes, dropped, stopped_reason, path} }` |

`fresh: true` asks for a frame captured after the request arrived (the live camera waits up to its read timeout,
2 s by default); `false` takes the newest frame. A replay in step mode serves the next frame of the recording on every
`observe` or subscription frame, whatever `fresh` says; its cursor is the source's, shared by all clients.

While recording, every frame the service processes is written (`kind: "observation"`, with its grid when one was
built); `rawFps > 0` also writes raw frames at that rate from a live or realtime source (`kind: "stream"`). Recordings
go under the service's `--record-root` (outside the repo), in the format of `real/camera/recording.py`, which the replay
source reads back.

### `include` names

| Name | Blob(s) | dtype, shape | Meaning |
| --- | --- | --- | --- |
| `grid` | `grid` | float32 (2, ny, nx) | channel 0: cloth mask (0 or 1); channel 1: height above the table (m), clipped to 0..`h_max_m`, 0 off the mask |
| `grid_aux` | `coverage`, `n_valid`, `filled`, `seen` | float32 / int32 / uint8 / uint8, (ny, nx) | cloth share of the cell's pixels; cloth pixels with a valid depth; mask cells whose height was filled from neighbours; cells any pixel landed in |
| `raw` | `raw` | uint8 (H, 2W, 3) | the side-by-side frame as captured (RGB, left eye first), scaled by `scale` |
| `left`, `right` | `left`, `right` | uint8 (H, W, 3) | the rectified images (RGB), scaled |
| `mask` | `mask` | uint8 (H, W) | the cloth mask in the rectified left image (0 or 1), scaled (nearest) |
| `disparity` | `disparity` | float32 (h, w) | px, over the pipeline's crop `roi`; NaN invalid |
| `depth` | `depth` | float32 (h, w) | m along the optical axis, over `roi`; NaN invalid |
| `height_map` | `height_map` | float32 (h, w) | m above the table (or the session's fitted plane), over `roi`; NaN invalid |

The grid is decision 034's (`real/depth/grid.py`): 5 mm cells over x −0.42..0.42 m and y −0.34..0.34 m of the table
frame (136 × 168), rows from y_max (the collar side) down to y_min, columns from x_min to x_max. The header repeats the
spec, so a client never hard-codes it. The table frame is `models/rig/placement.json`'s zone frame (origin at the
nominal shirt centre on the table top, +x from the left arm toward the right, +y toward the collar, z up).

## Binary observation frames (service → client)

One WebSocket binary message per observation, little-endian throughout:

```
offset 0   4 bytes   magic "BFC1"
offset 4   uint32    N, the header's length in bytes
offset 8   N bytes   header, UTF-8 JSON
           padding   zeros up to a multiple of 8
           blobs     each at the 8-byte-aligned offset its header entry gives, then zero padding to a multiple of 8
```

Header:

```json
{
  "type": "observation", "reqId": 3, "ok": true, "subscription": false, "protocolVersion": 1,
  "frame": {"index": 12, "source": "uvc", "mode": "HD2K", "eye_size": [2208, 1242],
            "t_capture_wall": 1796300000.123, "source_t_s": null, "age_s": 0.71},
  "timings_s": {"grab": 0.02, "rectify_view": 0.01, "mask": 0.03, "rectify": 0.002, "match": 0.53, "grid": 0.07,
                "process": 0.64, "encode": 0.0},
  "roi": [282, 0, 1927, 1242], "scale": 1,
  "grid": {"cell_m": 0.005, "x_min": -0.42, "x_max": 0.42, "y_min": -0.34, "y_max": 0.34, "h_max_m": 0.15,
           "shape": [136, 168], "channels": ["mask", "height"], "height_units": "m", "layout": "...", "...": "..."},
  "cloth_height_median_m": 0.004,
  "blobs": [{"name": "grid", "dtype": "float32", "shape": [2, 136, 168], "offset": 1240, "nbytes": 182784,
             "encoding": "raw"}]
}
```

- `dtype` is `uint8`, `int32` or `float32`; arrays are C order. A raw blob can be viewed in place
  (`new Float32Array(buffer, offset, nbytes / 4)` in a browser).
- `encoding` is `raw`, `jpeg` or `png`; for an encoded image `dtype` and `shape` describe the decoded image. Only the
  image names (`raw`, `left`, `right`, `mask`) are ever encoded; `mask` is always PNG.
- `age_s` is the time from capture (live) or from the replay producing the frame to the header being written: the
  frame's age when it left the service. `t_capture_wall` is the host's wall clock (s since the epoch); a replayed
  frame also carries `source_t_s`, its time in the recording.

Every reply to a request carries that request's `reqId`; requests on one connection are answered in order.

## Pushed text frames (no `reqId`)

| Frame | When |
| --- | --- |
| `{event: "camera_error", code, error}` | the live camera fails (`camera_not_found`, `camera_mode`, `camera_unplugged`); sent to every paired client once per change |
| `{event: "camera_ok"}` | the live camera streams again |
| `{event: "subscription_error", code, error}` | a subscription ended (`replay_end`, `pose_missing`, `calibration`, `mask_unavailable`, ...) |
| `{event: "recording_stopped", reason, frames, bytes, dropped, stopped_reason}` | the recorder stopped by itself (a bound reached, a write failed) |

## Errors

`{ reqId, ok: false, code, error }`, `error` a sentence for a human, `code` one of:

| `code` | Meaning |
| --- | --- |
| `pairing_failed` | first frame not a matching `auth` (then close 4401) |
| `camera_not_found` | no video device at the index, or it opened but sent no frame |
| `camera_mode` | the device sends frames of another size than the ZED Mini's side-by-side mode (the wrong camera, or a mode it does not give) |
| `camera_unplugged` | the stream stopped (no frame within the read timeout) |
| `calibration` | the frames do not match the calibration's capture mode |
| `pose_missing` | a pipeline output was asked for, but the service has no camera pose in the table frame |
| `mask_unavailable` | the grid needs a mask: the frame carries none, or background subtraction has no reference |
| `replay_end` | a step replay served its last frame |
| `recording` | the recorder refused or failed (no record root, bad trial name, already recording, a bound) |
| `bad_request` | malformed request, unknown op or `include`, an op that does not apply to this source |
| `internal` | anything else (a bug: report it) |

## For Simulo's generic real-camera observation source (robot-sim, later)

What a browser-side source needs, without anything specific to this rig:

1. Ask the user for the URL and pairing code, as the bridge panel does; keep the code in memory only.
2. Open `new WebSocket(url)`, set `binaryType = "arraybuffer"`, send `auth`, check
   `service.protocolVersion >= 1`, and refuse an older service.
3. Read `info.camera.grid` (shape, extent, channels) and build the observation tensor from it, not from constants.
4. At each policy step send `observe` with `include: ["grid"]` (and `fresh: true`), parse the binary frame as above,
   view the grid blob as a `Float32Array` of shape (2, ny, nx), and hand it to the step-level policy in place of the
   simulated camera's grid. A `camera_*` error or event is a fault for the executor to handle (stop the trial), never a
   frame to skip silently.
5. For a live preview, `subscribe` with `include: ["left"]`, `scale: 4`, `imageEncoding: "jpeg"` and a low `maxFps`,
   and decode with `createImageBitmap(new Blob([bytes], {type: "image/jpeg"}))`.

Not settled here, for that item: how Simulo maps a step boundary to `observe` (the executor's wait for joint readback
first), and whether it shows the service's `age_s` and errors in its hardware panel.
