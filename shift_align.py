"""
Metric camera-shift poses for Waymo InstantSplat rendering (StreetGaussians-style).

There is no alignment step anymore. init_geo_waymo.py builds every reconstruction in the
Waymo GLOBAL metric frame using exact GT poses (w2c = inv(ego_pose @ cam2ego @ OPENCV2DATASET))
and training freezes them (train_and_render_waymo.py runs WITHOUT --optim_pose). So a camera
shift is exact arithmetic on the GT mount -- no scale, no rotation, no depth, no MapAnything is
estimated at render time.

`build_shifted_w2c(scene_dir, frame_id, cam_id, shift)` returns the shifted world->cam pose:
translate the GT cam2ego by (forward, left, up) in the vehicle FLU frame (and optionally rotate
the camera in place by roll/pitch/yaw about the FLU axes), then compose with the GT ego pose and
the OpenCV axis fix. A zero shift reproduces the exact GT training pose, so the base render is
bit-consistent with the frozen-pose reconstruction.

(Replaces the old post-hoc estimator -- per-camera rotation from sparse_0 extrinsics + depth-fit
scale -- which mapped the shift through the wrong frame and drifted by metres; see ALIGNMENT.md.)
"""
import contextlib
import math
import os

import numpy as np

# Right-multiply an FLU cam2ego (x-forward, y-left, z-up) by this to get an OpenCV-convention
# cam2ego (x-right, y-down, z-forward); identical to StreetGaussians' opencv2camera. The
# translation column is untouched, so translating cam2ego BEFORE this multiply is convention-safe.
OPENCV2DATASET = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


# ---------------------------------------------------------------------------
# GT loaders (Waymo processed-scene layout)
# ---------------------------------------------------------------------------

def load_ego_pose(scene_dir, frame_id):
    """ego -> world (4x4, metric global Waymo coords)."""
    return np.loadtxt(os.path.join(scene_dir, "ego_pose", f"{frame_id}.txt")).reshape(4, 4)


def load_cam2ego(scene_dir, cam_id):
    """cam -> ego (4x4, FLU camera-local axes: x-forward, y-left, z-up)."""
    return np.loadtxt(os.path.join(scene_dir, "extrinsics", f"{cam_id}.txt")).reshape(4, 4)


def gt_w2c(scene_dir, frame_id, cam_id):
    """Unshifted GT world->cam in the metric global frame (== what init_geo_waymo.py wrote)."""
    return build_shifted_w2c(scene_dir, frame_id, cam_id, {})


# ---------------------------------------------------------------------------
# Shift application (pure GT arithmetic, vehicle FLU frame)
# ---------------------------------------------------------------------------

def euler_flu_to_rotmat(roll_deg, pitch_deg, yaw_deg):
    """Small rotation in the Waymo FLU frame: roll about forward(x), pitch about left(y),
    yaw about up(z), composed as Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def build_shifted_w2c(scene_dir, frame_id, cam_id, shift):
    """Shifted world->cam (4x4) for one camera, metric by construction.

    shift: dict with any of forward_m / left_m / up_m (translation, vehicle FLU, metres) and
    roll_deg / pitch_deg / yaw_deg (camera rotated in place about the FLU axes). Missing keys
    default to 0, so build_shifted_w2c(..., {}) is the exact GT pose.

    Translation matches the NTA-IoU convention: +left_m moves the camera towards vehicle-left,
    +forward_m towards vehicle-forward. The rotation acts about the camera centre (cam2ego's
    translation is untouched by the rotation)."""
    ego_pose = load_ego_pose(scene_dir, frame_id)
    cam2ego = load_cam2ego(scene_dir, cam_id).astype(np.float64).copy()

    dR = euler_flu_to_rotmat(shift.get("roll_deg", 0.0), shift.get("pitch_deg", 0.0), shift.get("yaw_deg", 0.0))
    cam2ego[:3, :3] = dR @ cam2ego[:3, :3]

    cam2ego[0, 3] += shift.get("forward_m", 0.0)
    cam2ego[1, 3] += shift.get("left_m", 0.0)
    cam2ego[2, 3] += shift.get("up_m", 0.0)

    c2w = ego_pose @ cam2ego @ OPENCV2DATASET
    return np.linalg.inv(c2w)
