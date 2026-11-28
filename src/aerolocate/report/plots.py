"""Figures for the report: spectrogram with detected curves, and the fused likelihood.

Matplotlib with the ``Agg`` backend, set before pyplot is imported — on a headless machine or
inside Docker, importing pyplot with an interactive backend selected is a hard failure, and
it happens at import time rather than at draw time, which makes it confusing to diagnose.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

#: Dark figure styling, so the report reads the same in either theme.
STYLE = {
    "figure.facecolor": "#14161a",
    "axes.facecolor": "#14161a",
    "axes.edgecolor": "#4a5160",
    "axes.labelcolor": "#d6dae2",
    "text.color": "#d6dae2",
    "xtick.color": "#9aa3b2",
    "ytick.color": "#9aa3b2",
    "grid.color": "#2a2f3a",
    "savefig.facecolor": "#14161a",
    "font.size": 9,
}


def spectrogram_figure(sp, detections: list[dict], out: Path, c: float = 340.3,
                       f_lo: float = 50.0, f_hi: float = 320.0) -> Path:
    """Whitened spectrogram with each detected Doppler curve drawn over it.

    The whole point of the Doppler method is that these curves are inaudible and invisible
    until you know where to look, so the figure exists to let a reader check the detector's
    claim rather than take it on trust.
    """
    from dopplertrack.doppler import ideal_curve

    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12, 4.2), dpi=130)
        band = (sp.f >= f_lo) & (sp.f <= f_hi)
        S = sp.S[band]
        vmin, vmax = np.quantile(S, (0.5, 0.999))
        ax.pcolormesh(sp.t / 60.0, sp.f[band], S, vmin=vmin, vmax=vmax,
                      cmap="magma", shading="nearest", rasterized=True)
        for i, d in enumerate(detections[:8]):
            t_cpa, f0, v, dm = d.get("t_cpa"), d.get("f0"), d.get("v"), d.get("d")
            if None in (t_cpa, f0, v, dm):
                continue
            tau = dm / max(v, 1e-6)
            tt = np.linspace(t_cpa - 3 * tau - 20, t_cpa + 3 * tau + 20, 500)
            curve = ideal_curve(tt, f0, v, dm, t_cpa - dm / c, c=c)
            style = "-" if d.get("confidence") == "high" else "--"
            ax.plot(tt / 60.0, curve, style, lw=1.4, alpha=0.95,
                    color=["#4fd1c5", "#f6ad55", "#90cdf4", "#fc8181",
                           "#b794f4", "#68d391", "#f687b3", "#faf089"][i % 8],
                    label=f"{d.get('confidence', '?')}: {f0:.0f} Hz, {v:.0f} m/s, {dm / 1000:.1f} km")
        ax.set_xlabel("minutes into the recording")
        ax.set_ylabel("frequency (Hz)")
        ax.set_ylim(f_lo, f_hi)
        ax.set_title("Whitened spectrogram with detected propeller Doppler curves", loc="left")
        if detections:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.3, labelcolor="#d6dae2")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    return out


def likelihood_figure(result, out: Path, top: int = 200) -> Path:
    """Fused log-likelihood of the candidates, geographically."""
    out.parent.mkdir(parents=True, exist_ok=True)
    order = result.order[: max(top, 10)]
    lat = result.lat[order]
    lon = result.lon[order]
    score = result.total[order]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=130)
        sc = ax.scatter(lon, lat, c=score, s=26, cmap="viridis", edgecolors="none")
        ax.scatter(lon[0], lat[0], marker="*", s=320, facecolor="none",
                   edgecolor="#ff6b6b", linewidth=1.6, label="rank 1")
        fig.colorbar(sc, ax=ax, label="fused log-likelihood")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title(f"Top {len(order)} candidates", loc="left")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8, framealpha=0.3, labelcolor="#d6dae2")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    return out


def contribution_figure(result, out: Path) -> Path:
    """What each module contributed to the winner — the figure to read first.

    A verdict with a tiny p-value that turns out to rest on a single module is a much weaker
    claim than the same p-value supported by three independent physical channels, and this is
    where that difference becomes visible.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    i = int(result.order[0])
    items = sorted(
        ((k, float(v[i])) for k, v in result.per_analyzer.items() if abs(float(v[i])) > 1e-9),
        key=lambda kv: kv[1],
    )
    if not items:
        items = [("(no module had an opinion)", 0.0)]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.2, 0.5 * len(items) + 1.4), dpi=130)
        colours = ["#68d391" if v > 0 else "#fc8181" for v in vals]
        ax.barh(names, vals, color=colours)
        ax.axvline(0, color="#4a5160", lw=1)
        ax.set_xlabel("contribution to the winner (log-likelihood, weighted)")
        ax.set_title("Which evidence drove the result", loc="left")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    return out


def enf_figure(series_t, series_f, ref_t=None, ref_f=None, offset: float | None = None,
               out: Path | None = None) -> Path | None:
    """Extracted mains frequency, over the matched span of the reference."""
    if out is None:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 3.2), dpi=130)
        t = np.asarray(series_t, float)
        if offset is not None:
            t = t + offset
            ax.set_xlabel("UTC seconds")
        else:
            ax.set_xlabel("seconds into the recording")
        ax.plot(t, np.asarray(series_f, float) * 1000.0, lw=1.0, color="#4fd1c5",
                label="extracted")
        if ref_t is not None and ref_f is not None and len(ref_t):
            m = (np.asarray(ref_t) >= t.min() - 60) & (np.asarray(ref_t) <= t.max() + 60)
            if m.any():
                ax.plot(np.asarray(ref_t)[m], np.asarray(ref_f)[m] * 1000.0, lw=1.0,
                        alpha=0.8, color="#f6ad55", label="reference")
        ax.set_ylabel("deviation (mHz)")
        ax.set_title("Electrical network frequency", loc="left")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.3, labelcolor="#d6dae2")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    return out
