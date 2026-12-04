"""Native render of a scripted fold: frames are streamed, never held (training/cloth/render.py, decision 028)."""

from __future__ import annotations

import tracemalloc

import cv2
import numpy as np
import pytest

from training.cloth import render
from training.cloth import scripted_fold as sf
from training.cloth.scene import SceneConfig, build_scene, with_overrides

SIZE = (320, 240)


class FakeRenderer:
    """Stands in for mujoco.Renderer (no GL context in tests): a grey image of the requested size."""

    def __init__(self, model, height: int, width: int):
        self.img = np.full((height, width, 3), 128, dtype=np.uint8)

    def update_scene(self, data, camera, option) -> None:
        pass

    def render(self) -> np.ndarray:
        return self.img.copy()

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def scene_and_frame():
    scene = build_scene(sf.seeded_garment(7, tuck=False), with_overrides(SceneConfig(), timestep=0.01))
    d = scene.data
    frame = {"time": 0.0, "phase": "start_settle", "qpos": d.qpos.copy(), "mocap_pos": d.mocap_pos.copy(), "mocap_quat": d.mocap_quat.copy()}
    return scene, frame


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_render_frames_yields_one_frame_at_a_time(monkeypatch, scene_and_frame):
    """The episode's length sets the frame count; holding every frame made render memory grow with it (1.45 GB per
    view for the first simulated fold). Iterating 200 frames must peak about as high as iterating 10."""
    monkeypatch.setattr(render.mujoco, "Renderer", FakeRenderer)
    scene, frame = scene_and_frame

    def consume(n: int):
        def go():
            for img in render.render_frames(scene, [frame] * n, "top", SIZE, "title"):
                assert img.shape == (SIZE[1], SIZE[0], 3)
        return go

    small, large = _peak(consume(10)), _peak(consume(200))
    assert large < 2 * small + 1024**2, f"10 frames {small / 1024**2:.1f} MB, 200 frames {large / 1024**2:.1f} MB"


def test_write_view_streams_frames_to_disk(monkeypatch, scene_and_frame, tmp_path):
    """write_view writes the raw PNGs and MP4 and the curated MP4 and still frame by frame: its peak does not grow
    with the frame count, and it writes every frame."""
    monkeypatch.setattr(render.mujoco, "Renderer", FakeRenderer)
    scene, frame = scene_and_frame
    peaks = {}
    for n in (10, 120):
        raw, clips = tmp_path / f"raw{n}", tmp_path / f"clips{n}"
        peaks[n] = _peak(lambda: render.write_view(scene, [frame] * n, "top", "title", 30.0, raw, clips, big=SIZE, small=(160, 120)))
        assert len(list((raw / "frames" / "top").glob("*.png"))) == n
        for p in (raw / "first-fold-top.mp4", clips / "first-fold-top.mp4"):
            cap = cv2.VideoCapture(str(p))
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
            cap.release()
        assert cv2.imread(str(clips / "first-fold-top-final.png")).shape == (120, 160, 3)
    assert peaks[120] < 2 * peaks[10] + 1024**2, {k: f"{v / 1024**2:.1f} MB" for k, v in peaks.items()}


def test_label_outline_stays_on_its_text():
    # OpenCV 5.1 advances thicker glyphs further: a thickness-3 outline under thickness-1 text drifted up to ~40 px right
    # of a 72-character title (seen in 20261204-001521-B-xpbd-render's rig top frames)
    import numpy as np
    from training.cloth import render

    title = "XPBD (robot-sim xpbd-serve, s40_cal), floating grippers, scripted fold"
    out = render._label(np.full((80, 1104, 3), 128, np.uint8), title, "t =  0.50 s  start_settle")
    white = np.nonzero((out[:40] > 200).all(axis=2))[1].max()
    dark = np.nonzero((out[:40] < 60).all(axis=2))[1].max()
    assert dark <= white + 3
