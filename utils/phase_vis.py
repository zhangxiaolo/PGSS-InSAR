"""Phase result visualization utilities."""

import os

import numpy as np


_PHASE_CMAP = "jet"
_QUALITY_CMAP = "hot"
_FONT_READY = False


def _setup_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as _fm

    prefer = ["Noto Sans CJK SC", "Source Han Sans CN", "Microsoft YaHei",
              "SimHei", "DejaVu Sans"]
    have = {f.name for f in _fm.fontManager.ttflist}
    for f in prefer:
        if f in have:
            plt.rcParams["font.sans-serif"] = [f]
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def _ensure_font():
    global _FONT_READY
    if not _FONT_READY:
        _setup_font()
        _FONT_READY = True


def _show_phase(ax, data, title, cmap="twilight", vmin=-np.pi, vmax=np.pi,
                cb_label="phase (rad)"):
    import matplotlib.pyplot as plt

    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("column (px)")
    ax.set_ylabel("row (px)")
    cb = plt.colorbar(im, ax=ax, orientation="vertical", shrink=0.90, pad=0.03)
    cb.set_label(cb_label)
    return im


def save_phase_visualization(input_phase, denoised_phase, quality=None,
                             filename="result", save_dir="vis_results",
                             phase_cmap=_PHASE_CMAP, quality_cmap=_QUALITY_CMAP,
                             show=False):
    """Save a PNG with input phase, denoised phase, and optional phase quality perception."""
    import matplotlib.pyplot as plt

    _ensure_font()

    input_phase = np.asarray(input_phase, dtype=float)
    denoised_phase = np.asarray(denoised_phase, dtype=float)
    has_quality = quality is not None

    if has_quality:
        quality_map = np.asarray(quality, dtype=float)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        _show_phase(axes[0], input_phase, "Input Phase (Noisy)", cmap=phase_cmap)
        _show_phase(axes[1], denoised_phase, "Denoised Phase", cmap=phase_cmap)
        _show_phase(axes[2], quality_map,
                    f"Phase Quality Perception (mean={np.nanmean(quality_map):.3f})",
                    cmap=quality_cmap, vmin=0, vmax=1,
                    cb_label="phase quality perception")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        _show_phase(axes[0], input_phase, "Input Phase (Noisy)", cmap=phase_cmap)
        _show_phase(axes[1], denoised_phase, "Denoised Phase", cmap=phase_cmap)

    plt.suptitle(filename, fontsize=14, y=1.02)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{filename}.png")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return save_path
