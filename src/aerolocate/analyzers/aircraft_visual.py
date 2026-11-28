"""Visible aircraft and contrails — the optical complement to the Doppler match.

If an aircraft is visible in a video, its apparent motion carries the same information the
Doppler curve does, from a different physical channel. Detecting it and matching the track
against the same ADS-B day index is therefore nearly free once the Doppler module has run.

The hard part is not detection, it is **orientation**. Absolute bearing to an aircraft needs
the camera's heading, field of view and tilt, and in practice none of them is known. So the
matched quantity is deliberately orientation-*invariant*: the **angular rate profile** of the
track — how fast the aircraft crosses the frame, and how that rate rises to a maximum and
falls away.

That profile has real information in it. For a straight pass, the angular rate peaks at
closest approach at ``v/d`` radians per second and falls as ``1/(1 + (vt/d)^2)``, so fitting
it yields ``v/d`` and the time of closest approach — exactly the two quantities the Doppler
join needs, measured optically. The remaining unknown is the absolute scale (pixels per
radian), which the camera's field of view sets; without it, ``v/d`` is known only up to that
factor, and the module reports the factor as the dominant uncertainty instead of assuming a
focal length.

Contrails are detected as elongated bright ridges via the Hessian's eigenvalues, and are
reported as context rather than matched: a contrail marks where an aircraft *was* over a
window of many minutes, with no usable timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind
from ..media import MediaBundle
from .base import Hints, register, skipped

#: A moving blob must be at least this small a fraction of the frame to be a distant aircraft.
MAX_BLOB_FRAC = 0.002
#: ... and must move at least this far between sampled frames to be moving at all.
MIN_TRACK_PX = 12.0
#: Minimum number of frames a track must appear in.
MIN_TRACK_FRAMES = 4
#: Typical phone/action-camera horizontal field of view, degrees. Only used to state the
#: scale ambiguity numerically; never assumed as truth.
NOMINAL_HFOV_DEG = 65.0


@dataclass
class Track:
    t: list[float] = field(default_factory=list)      # media seconds
    x: list[float] = field(default_factory=list)      # pixels
    y: list[float] = field(default_factory=list)
    area: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.t)

    def angular_rate_fit(self, width_px: int, hfov_deg: float = NOMINAL_HFOV_DEG):
        """Fit ``v/d`` and the closest-approach time from the apparent angular rate.

        Returns ``(v_over_d, t_cpa, rms)`` with ``v_over_d`` in radians per second under the
        *assumed* field of view. Scaling the assumed FOV scales ``v_over_d`` proportionally,
        which is the dominant uncertainty and is why this is reported as a ratio with its
        assumption attached rather than as a speed.
        """
        if len(self) < MIN_TRACK_FRAMES:
            return float("nan"), float("nan"), float("nan")
        t = np.asarray(self.t, float)
        px_per_rad = width_px / np.radians(hfov_deg)
        pos = np.asarray(self.x, float) / px_per_rad          # radians along the frame
        if len(t) < 4 or np.ptp(t) <= 0:
            return float("nan"), float("nan"), float("nan")
        rate = np.gradient(pos, t)
        i = int(np.argmax(np.abs(rate)))
        peak = float(abs(rate[i]))
        t_cpa = float(t[i])

        # fit rate(t) = peak / (1 + ((t - t_cpa) * peak)^2), the straight-pass profile
        def model(p):
            pk, tc = p
            return pk / (1.0 + ((t - tc) * pk) ** 2)

        from scipy.optimize import least_squares

        try:
            sol = least_squares(lambda p: model(p) - np.abs(rate), [peak, t_cpa],
                                bounds=([1e-6, t.min() - 60], [1.0, t.max() + 60]))
            pk, tc = float(sol.x[0]), float(sol.x[1])
            rms = float(np.sqrt(np.mean(sol.fun**2)))
        except Exception:                                      # noqa: BLE001
            return peak, t_cpa, float("nan")
        return pk, tc, rms


def detect_contrails(path: Path) -> dict:
    """Elongated bright linear structures in the sky, by Hessian ridge response."""
    import cv2

    from .shadow import sky_mask

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"found": 0}
    sk = sky_mask(bgr)
    if sk.mean() < 0.05:
        return {"found": 0, "note": "too little sky in frame"}
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    # Hessian eigenvalues: a ridge has one large-magnitude and one near-zero eigenvalue
    dxx = cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=5)
    dyy = cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=5)
    dxy = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=5)
    tmp = np.sqrt(np.maximum((dxx - dyy) ** 2 + 4 * dxy**2, 0.0))
    l1 = 0.5 * (dxx + dyy + tmp)
    l2 = 0.5 * (dxx + dyy - tmp)
    ridge = np.maximum(np.abs(l2) - np.abs(l1), 0.0)
    ridge = np.where(sk, ridge, 0.0)
    thresh = float(np.quantile(ridge[sk], 0.999)) if sk.sum() > 100 else 0.0
    mask = (ridge >= max(thresh, 1e-4)).astype(np.uint8)
    n, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for i in range(1, n):
        w, h, area = stats[i, 2], stats[i, 3], stats[i, 4]
        if area < 150:
            continue
        elong = max(w, h) / max(min(w, h), 1)
        if elong >= 6.0:
            found.append({"length_px": int(max(w, h)), "elongation": round(float(elong), 1),
                          "area_px": int(area)})
    return {"found": len(found), "contrails": found[:8]}


def detect_tracks(frames: list[Path], every_s: float) -> list[Track]:
    """Small bright movers against sky, linked across frames by nearest neighbour.

    Nearest-neighbour linking is adequate here precisely because the targets are sparse: at a
    10 s frame interval there is rarely more than one aircraft in frame, and a tracker with
    more machinery would add failure modes without adding detections.
    """
    import cv2

    from .shadow import sky_mask

    per_frame: list[list[tuple[float, float, float]]] = []
    for p in frames:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            per_frame.append([])
            continue
        sk = sky_mask(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if sk.mean() < 0.05:
            per_frame.append([])
            continue
        inside = gray[sk]
        # an aircraft against sky is a *dark* speck against bright sky far more often than a
        # bright one, so look for outliers in both directions
        lo = float(np.quantile(inside, 0.001))
        hi = float(np.quantile(inside, 0.999))
        odd = sk & ((gray <= lo) | (gray >= hi))
        n, labels, stats, cent = cv2.connectedComponentsWithStats(odd.astype(np.uint8), 8)
        frame_area = gray.size
        blobs = []
        for i in range(1, n):
            area = float(stats[i, 4])
            if area < 4 or area / frame_area > MAX_BLOB_FRAC:
                continue
            blobs.append((float(cent[i][0]), float(cent[i][1]), area))
        per_frame.append(blobs)

    tracks: list[Track] = []
    for fi, blobs in enumerate(per_frame):
        t = fi * every_s
        for bx, by, area in blobs:
            home = None
            for tr in tracks:
                if not len(tr) or t - tr.t[-1] > 3 * every_s:
                    continue
                if np.hypot(bx - tr.x[-1], by - tr.y[-1]) < 220.0:
                    home = tr
                    break
            if home is None:
                home = Track()
                tracks.append(home)
            home.t.append(t)
            home.x.append(bx)
            home.y.append(by)
            home.area.append(area)

    out = []
    for tr in tracks:
        if len(tr) < MIN_TRACK_FRAMES:
            continue
        span = float(np.hypot(tr.x[-1] - tr.x[0], tr.y[-1] - tr.y[0]))
        if span < MIN_TRACK_PX:
            continue
        out.append(tr)
    return out


class AircraftVisualAnalyzer:
    name = "aircraft_visual"
    tier = 2
    pass_no = 2

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if bundle.info.kind == "video":
            return None
        if bundle.info.kind == "image":
            return None            # a still can still show a contrail
        return "this module needs video frames or an image"

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        frames = [Path(p) for p in bundle.frames(max_frames=40)]
        contrails = detect_contrails(frames[0]) if frames else {"found": 0}

        tracks: list[Track] = []
        fits: list[dict] = []
        if bundle.info.kind == "video" and len(frames) >= MIN_TRACK_FRAMES:
            tracks = detect_tracks(frames, bundle.frame_every_s)
            width = bundle.info.width or 1280
            for tr in tracks:
                v_over_d, t_cpa, rms = tr.angular_rate_fit(width)
                if not np.isfinite(v_over_d):
                    continue
                fits.append({
                    "frames": len(tr),
                    "t_cpa_media_s": round(t_cpa, 1),
                    "v_over_d_rad_per_s": round(v_over_d, 5),
                    "implied_v_over_d_at_nominal_fov": round(v_over_d, 5),
                    "fit_rms": None if not np.isfinite(rms) else round(rms, 5),
                })

        detail = {
            "contrails": contrails,
            "tracks": len(tracks),
            "track_fits": fits,
            "frame_interval_s": bundle.frame_every_s,
            "scale_assumption": (
                f"angular rates assume a {NOMINAL_HFOV_DEG:.0f}° horizontal field of view. "
                "v/d scales linearly with that assumption, which is the dominant uncertainty; "
                "supply the camera's focal length to remove it."
            ),
            "limitation": (
                "absolute bearing needs the camera's heading, tilt and field of view, none of "
                "which is normally known, so only the orientation-invariant angular-rate "
                "profile is used — it yields v/d and the closest-approach time, not a position."
            ),
        }

        if not fits and not contrails.get("found"):
            return [
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=(
                        "no visible aircraft track or contrail found "
                        f"in {len(frames)} sampled frame(s)"
                    ),
                    confidence=0.0, weight=0.0, detail=detail,
                )
            ]

        parts = []
        if fits:
            parts.append(
                f"{len(fits)} aircraft track(s) fitted; closest approach at "
                + ", ".join(f"{f['t_cpa_media_s']:.0f} s" for f in fits[:3])
            )
        if contrails.get("found"):
            parts.append(f"{contrails['found']} contrail-like ridge(s)")

        return [
            Evidence(
                analyzer=self.name,
                # The fitted v/d and CPA time are inputs a Doppler-style join could use, but
                # on their own they are not a location, so this carries no spatial weight.
                kind=EvidenceKind.CATEGORICAL if fits else EvidenceKind.NEGATIVE,
                summary="; ".join(parts)
                + " — measured optically; this constrains geometry, not position",
                confidence=0.3 if fits else 0.1,
                weight=0.0,
                detail=detail,
            )
        ]


register(AircraftVisualAnalyzer())
