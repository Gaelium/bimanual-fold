"""Typed errors of the camera service. Each carries the `code` the wire protocol sends (PROTOCOL.md, "Errors")."""

from __future__ import annotations


class CameraServiceError(RuntimeError):
    """Base class; `code` is the wire code."""

    code = "camera_error"


class CameraNotFound(CameraServiceError):
    """No video device at the index, or it opened but delivered no frame."""

    code = "camera_not_found"


class CameraModeError(CameraServiceError):
    """The device delivers frames of another size than the ZED Mini's side-by-side mode asked for: the wrong device (a
    built-in webcam), or a mode the camera or the OS backend does not give."""

    code = "camera_mode"


class CameraUnplugged(CameraServiceError):
    """The stream stopped: no frame within the read timeout after it had been streaming."""

    code = "camera_unplugged"


class CalibrationError(CameraServiceError):
    """Calibration missing, unreadable, or for another capture mode than the frames."""

    code = "calibration"


class PoseMissing(CameraServiceError):
    """A grid, depth or height map was asked for, but the service has no camera pose in the table frame."""

    code = "pose_missing"


class MaskUnavailable(CameraServiceError):
    """The grid needs a cloth mask: the frame carries none, or background subtraction has no reference yet."""

    code = "mask_unavailable"


class ReplayEnded(CameraServiceError):
    """A replay in step mode served its last frame (and does not loop)."""

    code = "replay_end"


class RecordingError(CameraServiceError):
    """The recorder refused (bad trial name, already recording, over its bounds) or failed to write."""

    code = "recording"


class BadRequest(CameraServiceError):
    """A malformed request or an op that does not apply to this source."""

    code = "bad_request"
