"""E1's local camera service (spec 9 E1, last bullet; decision 034 and its addendum).

The ZED Mini's raw side-by-side stream (live over UVC with OpenCV, or a replayed recording of rendered pairs) goes
through decision 034's frozen pipeline: factory rectification, SGBM, heights, the observation grid. A WebSocket server on
loopback serves frames, height maps and grids to paired clients under robot-sim's bridge rules (loopback bind, Origin
allowlist, pairing code as the first frame, a protocol version the client checks). A recorder writes trial logs (spec 9
E4: raw stereo frames and observation grids) in the format the replay source reads.

Modules: errors (typed errors with wire codes), frames, sources (UVC and replay), recording (format, writer, reader,
the converter from decision 034's rendered pairs), masks (the cloth mask in the rectified left image), processor (the
frozen pipeline per frame), wire (binary message layout), service (the server), client (a synchronous Python client),
synthetic (test scenes), bench (the registered latency run). The wire format is documented in PROTOCOL.md.
"""
