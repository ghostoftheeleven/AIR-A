"""Local-only monocular tracker for the three printed P1 fiducials.
Decode presentation timestamps, correct a two-point background similarity,
and verify dimensions, pose, dropout, time ordering and vertical travel.
No camera/network APIs. Input must be an existing local video file.
"""

from dataclasses import dataclass
from math import degrees
from pathlib import Path

import numpy as np

MOBILE = 7
FIXED = (12, 19)


def fiducial_array(code):
    import cv2

    table = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.generateImageMarker(table, code, 6)


def detector():
    import cv2

    cv2.setNumThreads(1)
    a = cv2.aruco
    opts = a.DetectorParameters()
    opts.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX
    opts.cornerRefinementWinSize = 4
    return a.ArucoDetector(a.getPredefinedDictionary(a.DICT_4X4_50), opts)


def find(raster, lookup):
    corners, labels, _ = lookup.detectMarkers(raster)
    if labels is None:
        return {}
    labels = np.asarray(labels).reshape(-1)
    blocks = np.asarray(corners, dtype=float).reshape(-1, 4, 2)
    return {
        int(i): p
        for i, p in zip(labels, blocks)
        if i in (MOBILE, *FIXED)
        and np.count_nonzero(labels == i) == 1
        and np.isfinite(p).all()
    }


def scan(path, start=0.0, stop=None):
    """Yield timestamps relative to first displayed frame. Keep the decoded PTS.

    Pass an opened local binary file into PyAV. Supplied stream paths, web
    playlists and device URIs are outside this reader's purpose.
    """
    import av

    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in {
        ".mp4",
        ".mov",
        ".m4v",
        ".mkv",
        ".webm",
        ".avi",
    }:
        raise ValueError("Нужен существующий локальный видеофайл")
    if (
        not np.isfinite(start)
        or start < 0
        or (stop is not None and (not np.isfinite(stop) or stop <= start))
    ):
        raise ValueError("Проверьте границы фрагмента")
    implementation = detector()
    first = last = None
    with (
        path.open("rb") as src,
        av.open(
            src,
            mode="r",
            options={
                "protocol_whitelist": "file,pipe",
                "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
            },
        ) as video,
    ):
        if not video.streams.video:
            raise ValueError("Нет дорожки видео")
        track = video.streams.video[0]
        track.codec_context.thread_count = 2
        for frame in video.decode(track):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Потеряны метки времени исходного видео")
            now = frame.pts * frame.time_base
            if first is None:
                first = now
            t = float(now - first)
            if t < start:
                continue
            if stop is not None and t > stop:
                break
            if last is not None and t <= last:
                raise ValueError("Временная шкала видео не монотонна")
            last = t
            img = frame.to_ndarray(format="gray")
            yield t, find(img, implementation)


def cpx(xy):
    return xy[..., 0] + 1j * xy[..., 1]


def span(v):
    return float(np.ptp(v))


def quantile(v, p=0.95):
    return float(np.quantile(v, p))


def robust_range(v):
    return quantile(v, 0.99) - quantile(v, 0.01)


@dataclass(frozen=True)
class Track:
    t: np.ndarray
    x_mm: np.ndarray
    z_mm: np.ndarray
    tilt_deg: np.ndarray
    px: np.ndarray
    info: dict

    def rows(self):
        for t, x, z, a, pix in zip(
            self.t, self.x_mm, self.z_mm, self.tilt_deg, self.px
        ):
            yield {"t_s": t, "x_mm": x, "z_mm": z, "tilt_deg": a, "side_px": pix}

    def geometry(self, result):
        """Check that the marker follows the arc of a translating body."""
        a = result.calc - result.point[5]
        length = result.rig.length_mm
        q = a * 1000.0 / length
        expected = length * (1.0 - np.sqrt(np.clip(1.0 - q * q, 0.0, 1.0)))
        err = self.z_mm - expected
        dev = err - np.median(err)
        rms = float(np.mean(dev**2) ** 0.5)
        flags = list(self.info["flags"])
        if rms > max(0.7, 0.12 * span(expected)):
            flags.append("движение по вертикали не согласуется с дугой")
        return {
            **self.info,
            "rise_mm": span(expected),
            "height_rms_mm": rms,
            "height_p95_mm": quantile(abs(dev)),
            "flags": flags,
        }


def recover(raw, side_mm=36.0):
    if not np.isfinite(side_mm) or side_mm <= 0:
        raise ValueError("Укажите фактическую сторону чёрной рамки в мм")
    times = []
    obs = []
    missing = {k: 0 for k in (MOBILE, *FIXED)}
    count = 0
    last = None
    for t, frame in raw:
        if not np.isfinite(t) or (last is not None and t <= last):
            raise ValueError("Неупорядоченные метки времени")
        last = t
        count += 1
        for k in missing:
            if k not in frame:
                missing[k] += 1
        if not all(k in frame for k in missing):
            continue
        obs.append(np.stack([frame[k] for k in missing]))
        times.append(t)
    if len(obs) < 50:
        raise ValueError(
            f"Недостаточно кадров со всеми метками ({len(obs)}/{count}). Пропущено {missing}"
        )
    t = np.array(times, dtype=float)
    xy = np.array(obs, dtype=float)
    if xy.shape != (len(t), 3, 4, 2) or not np.isfinite(xy).all():
        raise ValueError("Ошибка координат")
    z = cpx(xy)
    left, right = z[:, 1].mean(axis=1), z[:, 2].mean(axis=1)
    base = right - left
    middle = 0.5 * (left + right)
    wid = np.abs(base)
    if np.min(wid) < 70:
        raise ValueError("Разнесите две неподвижные метки по краям кадра")
    # Keep the actual axis defined by gravity at the start of the take.
    # Camera roll is allowed. The top of tag 7 establishes the +X direction.
    mult = base[0] / base
    rect = (z[:, 0] - middle[:, None]) * mult[:, None]
    u = 0.5 * (rect[:, 1] - rect[:, 0] + rect[:, 2] - rect[:, 3])
    side = np.abs(rect - np.roll(rect, -1, axis=1))
    width = side.mean(axis=1)
    px = float(np.median(width))
    if np.min(width) < 22 or np.min(abs(u)) < 20 or np.min(side) < 12:
        raise ValueError("Метка слишком мала или снята под острым углом")
    angle = np.unwrap(np.angle(u))
    horizontal = np.exp(-1j * np.median(angle))
    pose = (angle - np.median(angle)) * 180 / np.pi
    center = rect.mean(axis=1) * horizontal * side_mm / px
    x = center.real
    y = -center.imag
    # Subtract constants only. Retain all frame-to-frame motion.
    x -= np.median(x)
    y -= np.median(y)
    skew = np.ptp(side, axis=1) / width
    fixed_scale = np.abs(z[:, 1:] - np.roll(z[:, 1:], -1, axis=2)).mean(axis=2)
    fixed_consistency = fixed_scale / wid[:, None]
    change = 100 * max(
        robust_range(rows) / np.median(rows) for rows in fixed_consistency.T
    )
    info = {
        "total_frames": count,
        "valid_frames": len(t),
        "dropout": 1.0 - len(t) / count,
        "missing": missing,
        "median_fps_observed": 1.0 / float(np.median(np.diff(t))),
        "max_gap_s": float(np.max(np.diff(t))),
        "mark_mm": float(side_mm),
        "side_px": px,
        "fixed_min_side_px": float(fixed_scale.min()),
        "fixed_rotation_range_deg": degrees(robust_range(np.unwrap(np.angle(base)))),
        "fixed_span_change_pct": 100.0 * robust_range(wid) / np.median(wid),
        "fixed_scale_change_pct": float(change),
        "fixed_translation_p95_px": quantile(abs(middle - np.median(middle))),
        "tilt_range_deg": robust_range(pose),
        "moving_scale_change_pct": 100.0 * robust_range(width) / px,
        "marker_skew_p95_pct": 100.0 * quantile(skew),
    }
    flags = []
    for val, threshold, msg in [
        (1 - len(t) / count, 0.08, "потеряно больше 8% кадров"),
        (60.0 - px, 0.0, "сторона метки меньше 60 пикселей"),
        (robust_range(pose), 1.2, "наклон метки меняется более чем на 1,2°"),
        (
            info["moving_scale_change_pct"],
            2.5,
            "аппарат заметно меняет расстояние до камеры",
        ),
        (info["marker_skew_p95_pct"], 6.0, "нефронтальная съёмка или размытые края"),
        (change, 3.5, "меняется масштаб неподвижных меток"),
        (info["fixed_span_change_pct"], 1.5, "масштаб фона нестабилен"),
        (info["fixed_rotation_range_deg"], 1.0, "поворот камеры"),
        (
            info["fixed_translation_p95_px"] / px,
            0.12,
            "камера смещается относительно фона",
        ),
    ]:
        if val > threshold:
            flags.append(msg)
    info["flags"] = flags
    return Track(t, x, y, pose, width, info)
