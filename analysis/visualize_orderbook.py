#!/usr/bin/env python3
"""Visualize limit order book snapshots and optional CNN activations.

Examples:
  python visualize_orderbook.py --csv Data/BTCUSDT_20260427-154206_20260428-154207.csv --levels 25

  python visualize_orderbook.py --csv Data/BTCUSDT_20260427-154206_20260428-154207.csv \
      --levels 25 --start 20000 --frames 300 --stride 2 --gif orderbook.gif

  python visualize_orderbook.py --csv Data/BTCUSDT_20260427-154206_20260428-154207.csv \
      --levels 25 --time-steps 250 --ckpt btcusdt_10s_l25_ts250.ckpt --cnn

  python visualize_orderbook.py --csv Data/BTCUSDT_20260427-154206_20260428-154207.csv \
      --levels 25 --surface --surface-show
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Render LOB heatmaps and CNN activations.")
    p.add_argument("--csv", required=True, help="LOB CSV file.")
    p.add_argument("--levels", type=int, default=25, help="Book levels to render.")
    p.add_argument("--start", type=int, default=0, help="First row to visualize.")
    p.add_argument("--frames", type=int, default=300, help="Number of rows/frames.")
    p.add_argument("--stride", type=int, default=1, help="Row stride between frames.")
    p.add_argument("--out-dir", default="orderbook_viz", help="Output directory.")
    p.add_argument("--png", default="orderbook_heatmap.png", help="Heatmap filename.")
    p.add_argument("--gif", default=None, help="Optional animated GIF filename.")
    p.add_argument("--fps", type=int, default=12, help="GIF frames per second.")
    p.add_argument("--ckpt", default=None, help="Optional checkpoint for CNN activation.")
    p.add_argument("--cnn", action="store_true", help="Also render CNN activation heatmap.")
    p.add_argument(
        "--surface",
        action="store_true",
        help="Render a 3D time/price/cumulative-depth surface.",
    )
    p.add_argument(
        "--surface-png",
        default="orderbook_ravine_3d.png",
        help="3D surface filename.",
    )
    p.add_argument(
        "--surface-show",
        action="store_true",
        help="Open the 3D surface in an interactive Matplotlib window.",
    )
    p.add_argument(
        "--surface-x",
        default="level",
        choices=["level", "bp"],
        help="3D X axis: stable signed level index or actual bp distance from mid.",
    )
    p.add_argument(
        "--surface-elev",
        type=float,
        default=34.0,
        help="3D view elevation angle.",
    )
    p.add_argument(
        "--surface-azim",
        type=float,
        default=-62.0,
        help="3D view azimuth angle.",
    )
    p.add_argument(
        "--surface-alpha",
        type=float,
        default=0.96,
        help="3D surface opacity.",
    )
    p.add_argument(
        "--surface-smooth",
        type=int,
        default=3,
        help="Odd moving-average window for smoothing the 3D surface; use 1 to disable.",
    )
    p.add_argument(
        "--surface-no-mid-gap",
        action="store_true",
        help="Do not insert a zero-depth midline valley between bid and ask surfaces.",
    )
    p.add_argument("--time-steps", type=int, default=250, help="Model sequence length.")
    p.add_argument(
        "--features",
        default="spread,obi,depth_imbalance,microprice,vol,ema,rsi",
        help="Extra feature list used by the training script.",
    )
    return p.parse_args()


def require_columns(df, levels):
    cols = ["elapsed_ms", "mid"]
    for side in ("bid", "ask"):
        for kind in ("px", "sz"):
            cols.extend(f"{side}_{kind}_{i}" for i in range(1, levels + 1))
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def load_window(path, levels, start, frames, stride):
    df = pd.read_csv(path)
    if "snapshot_ok" in df.columns:
        df = df[df["snapshot_ok"] == 1].reset_index(drop=True)
    require_columns(df, levels)

    idx = start + np.arange(frames) * stride
    idx = idx[idx < len(df)]
    if idx.size == 0:
        raise ValueError("Requested window is outside the CSV.")
    rows = df.iloc[idx].reset_index(drop=True)

    bid_sz = rows[[f"bid_sz_{i}" for i in range(1, levels + 1)]].to_numpy(float)
    ask_sz = rows[[f"ask_sz_{i}" for i in range(1, levels + 1)]].to_numpy(float)
    bid_px = rows[[f"bid_px_{i}" for i in range(1, levels + 1)]].to_numpy(float)
    ask_px = rows[[f"ask_px_{i}" for i in range(1, levels + 1)]].to_numpy(float)
    mid = rows["mid"].to_numpy(float)
    elapsed = rows["elapsed_ms"].to_numpy(float)

    if elapsed.size:
        elapsed = (elapsed - elapsed[0]) / 1000.0
    return rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed


def color_ramp(v):
    v = float(np.clip(v, 0.0, 1.0))
    stops = np.array(
        [
            [35, 28, 87],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=float,
    )
    pos = v * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    f = pos - i
    rgb = (stops[i] * (1 - f) + stops[i + 1] * f).astype(int)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def write_heatmap_svg(path, matrix, title, x_labels, y_label, mid=None, elapsed=None):
    rows, cols = matrix.shape
    cell_w = 10
    cell_h = 3 if rows > 120 else 5
    left = 72
    top = 48
    heat_w = cols * cell_w
    heat_h = rows * cell_h
    mid_h = 130 if mid is not None else 0
    width = left + heat_w + 36
    height = top + heat_h + mid_h + 70

    finite = matrix[np.isfinite(matrix)]
    lo = float(np.percentile(finite, 2)) if finite.size else 0.0
    hi = float(np.percentile(finite, 98)) if finite.size else 1.0
    scale = max(hi - lo, 1e-12)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="28" font-family="Arial" font-size="20" '
        f'font-weight="700">{title}</text>',
        f'<text x="18" y="{top + heat_h / 2}" font-family="Arial" '
        f'font-size="13" transform="rotate(-90 18 {top + heat_h / 2})">{y_label}</text>',
    ]

    for r in range(rows):
        y = top + (rows - 1 - r) * cell_h
        for c in range(cols):
            v = (matrix[r, c] - lo) / scale
            parts.append(
                f'<rect x="{left + c * cell_w}" y="{y}" width="{cell_w}" '
                f'height="{cell_h}" fill="{color_ramp(v)}"/>'
            )

    split_x = left + cols * cell_w / 2
    parts.append(
        f'<line x1="{split_x}" y1="{top}" x2="{split_x}" y2="{top + heat_h}" '
        'stroke="white" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{left}" y="{top + heat_h + 24}" font-family="Arial" '
        f'font-size="13">{x_labels[0]}</text>'
    )
    parts.append(
        f'<text x="{split_x - 18}" y="{top + heat_h + 24}" font-family="Arial" '
        f'font-size="13">{x_labels[1]}</text>'
    )
    parts.append(
        f'<text x="{split_x + 6}" y="{top + heat_h + 24}" font-family="Arial" '
        f'font-size="13">{x_labels[2]}</text>'
    )
    parts.append(
        f'<text x="{left + heat_w - 26}" y="{top + heat_h + 24}" '
        f'font-family="Arial" font-size="13">{x_labels[3]}</text>'
    )

    if mid is not None and len(mid) > 1:
        chart_top = top + heat_h + 55
        chart_h = 90
        chart_w = heat_w
        xvals = elapsed if elapsed is not None and len(elapsed) == len(mid) else np.arange(len(mid))
        x_span = max(float(xvals[-1] - xvals[0]), 1e-12)
        y_span = max(float(np.max(mid) - np.min(mid)), 1e-12)
        pts = []
        for x, yv in zip(xvals, mid):
            px = left + (float(x - xvals[0]) / x_span) * chart_w
            py = chart_top + chart_h - ((float(yv - np.min(mid)) / y_span) * chart_h)
            pts.append(f"{px:.2f},{py:.2f}")
        parts.extend(
            [
                f'<text x="{left}" y="{chart_top - 12}" font-family="Arial" '
                f'font-size="15" font-weight="700">Mid price over the same window</text>',
                f'<rect x="{left}" y="{chart_top}" width="{chart_w}" height="{chart_h}" '
                'fill="none" stroke="#cccccc"/>',
                f'<polyline points="{" ".join(pts)}" fill="none" stroke="#222222" '
                'stroke-width="1.7"/>',
            ]
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def render_orderbook_heatmap(args, out_dir):
    rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed = load_window(
        args.csv, args.levels, args.start, args.frames, args.stride
    )
    book = np.concatenate([bid_sz[:, ::-1], ask_sz], axis=1)
    book = np.log1p(book)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        svg_path = out_dir / Path(args.png).with_suffix(".svg")
        write_heatmap_svg(
            svg_path,
            book,
            "Order book depth through time",
            [f"B{args.levels}", "B1", "A1", f"A{args.levels}"],
            "Time step",
            mid=mid,
            elapsed=elapsed,
        )
        return svg_path, rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed

    fig, (ax_book, ax_mid) = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        height_ratios=[4, 1],
        constrained_layout=True,
    )
    im = ax_book.imshow(book, aspect="auto", origin="lower", cmap="viridis")
    ax_book.axvline(args.levels - 0.5, color="white", lw=1.2, alpha=0.9)
    ax_book.set_title("Order book depth through time")
    ax_book.set_ylabel("Time step")
    ax_book.set_xlabel("Bid levels (left) | Ask levels (right)")
    tick_pos = [0, args.levels - 1, args.levels, args.levels * 2 - 1]
    tick_lab = [f"B{args.levels}", "B1", "A1", f"A{args.levels}"]
    ax_book.set_xticks(tick_pos, tick_lab)
    cbar = fig.colorbar(im, ax=ax_book)
    cbar.set_label("log(1 + size)")

    x = elapsed if elapsed.size == len(mid) else np.arange(len(mid))
    ax_mid.plot(x, mid, color="#222222", lw=1.3)
    ax_mid.set_title("Mid price over the same window")
    ax_mid.set_xlabel("Seconds from first frame")
    ax_mid.set_ylabel("Mid")

    png_path = out_dir / args.png
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return png_path, rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed


def render_gif(args, out_dir, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    gif_path = out_dir / args.gif
    recent = max(5, min(80, len(mid)))
    fig, (ax_ladder, ax_mid) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        width_ratios=[1, 1],
        constrained_layout=True,
    )

    def draw(i):
        ax_ladder.clear()
        ax_mid.clear()

        y_bid = np.arange(-args.levels, 0)
        y_ask = np.arange(1, args.levels + 1)
        ax_ladder.barh(y_bid, bid_sz[i][::-1], color="#2ca25f", alpha=0.85)
        ax_ladder.barh(y_ask, ask_sz[i], color="#de2d26", alpha=0.85)
        ax_ladder.axhline(0, color="#222222", lw=1)
        ax_ladder.set_title(f"LOB frame {i + 1}/{len(mid)}")
        ax_ladder.set_xlabel("Size")
        ax_ladder.set_ylabel("Level around mid")

        lo = max(0, i - recent + 1)
        x = elapsed[lo : i + 1] if elapsed.size == len(mid) else np.arange(lo, i + 1)
        ax_mid.plot(x, mid[lo : i + 1], color="#222222", lw=1.6)
        ax_mid.scatter(x[-1:], mid[i : i + 1], color="#d94801", s=35, zorder=3)
        ax_mid.set_title("Mid price trail")
        ax_mid.set_xlabel("Seconds from first frame")
        ax_mid.set_ylabel("Mid")

    anim = FuncAnimation(fig, draw, frames=len(mid), interval=1000 / args.fps)
    anim.save(gif_path, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    return gif_path


def render_depth_surface(args, out_dir):
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "3D surface output requires matplotlib. Install requirements first."
        ) from exc

    _rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed = load_window(
        args.csv, args.levels, args.start, args.frames, args.stride
    )

    if args.surface_x == "bp":
        bid_dist = (bid_px - mid[:, None]) / mid[:, None] * 1e4
        ask_dist = (ask_px - mid[:, None]) / mid[:, None] * 1e4
        if args.surface_no_mid_gap:
            x = np.concatenate([bid_dist[:, ::-1], ask_dist], axis=1)
        else:
            x = np.concatenate(
                [bid_dist[:, ::-1], np.zeros((len(elapsed), 1)), ask_dist], axis=1
            )
        x_label = "Price distance from mid, bp"
    else:
        if args.surface_no_mid_gap:
            signed_levels = np.concatenate(
                [
                    -np.arange(args.levels, 0, -1, dtype=float),
                    np.arange(1, args.levels + 1, dtype=float),
                ]
            )
        else:
            signed_levels = np.concatenate(
                [
                    -np.arange(args.levels, 0, -1, dtype=float),
                    np.array([0.0]),
                    np.arange(1, args.levels + 1, dtype=float),
                ]
            )
        x = np.repeat(signed_levels[None, :], len(elapsed), axis=0)
        x_label = "Signed book level around mid"
    y = np.repeat(elapsed[:, None], x.shape[1], axis=1)

    bid_cum = np.cumsum(bid_sz, axis=1)[:, ::-1]
    ask_cum = np.cumsum(ask_sz, axis=1)
    if args.surface_no_mid_gap:
        z = np.concatenate([bid_cum, ask_cum], axis=1)
    else:
        z = np.concatenate([bid_cum, np.zeros((len(elapsed), 1)), ask_cum], axis=1)
    z = np.log1p(z)

    smooth = max(1, int(args.surface_smooth))
    if smooth > 1:
        if smooth % 2 == 0:
            smooth += 1
        pad = smooth // 2
        kernel = np.ones(smooth, dtype=float) / smooth
        z = np.apply_along_axis(
            lambda row: np.convolve(np.pad(row, pad, mode="edge"), kernel, mode="valid"),
            1,
            z,
        )
        z = np.apply_along_axis(
            lambda col: np.convolve(np.pad(col, pad, mode="edge"), kernel, mode="valid"),
            0,
            z,
        )
        if not args.surface_no_mid_gap:
            mid_col = args.levels
            z[:, mid_col] = 0.0

    zmax = float(np.nanpercentile(z, 99.0))
    if zmax > 0:
        z = np.clip(z, 0, zmax)

    fig = plt.figure(figsize=(13, 8), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        x,
        y,
        z,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        shade=True,
        alpha=args.surface_alpha,
        rcount=min(160, z.shape[0]),
        ccount=min(80, z.shape[1]),
    )

    z_floor = float(np.nanmin(z))
    ax.plot(
        np.zeros_like(elapsed),
        elapsed,
        np.full_like(elapsed, z_floor),
        color="#111111",
        linewidth=2.4,
    )
    ax.contour(
        x,
        y,
        z,
        zdir="z",
        offset=z_floor,
        levels=10,
        cmap="viridis",
        linewidths=0.7,
        alpha=0.55,
    )
    ax.set_title("Order book cumulative-depth ravine", pad=18)
    ax.set_xlabel(x_label, labelpad=10)
    ax.set_ylabel("Seconds")
    ax.set_zlabel("log(1 + cumulative size)")
    ax.view_init(elev=args.surface_elev, azim=args.surface_azim)
    ax.set_zlim(z_floor, float(np.nanmax(z)) * 1.04)
    ax.grid(True, alpha=0.25)
    ax.xaxis.pane.set_facecolor((1, 1, 1, 0.0))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 0.0))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 0.0))
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.08, label="log cumulative depth")

    path = out_dir / args.surface_png
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if args.surface_show:
        plt.show()
    plt.close(fig)
    return path


def render_cnn_activation(args, out_dir):
    import torch
    from train_cnn_lstm import CNNLSTM, load_features

    feature_list = [f.strip() for f in args.features.split(",") if f.strip()]
    feats, _mid = load_features(
        args.csv,
        args.levels,
        100,
        60,
        "mid",
        "log",
        False,
        1e-5,
        1e-3,
        feature_list,
        50,
        20,
        14,
    )
    if args.start + args.time_steps > len(feats):
        raise ValueError("CNN window is outside the feature array.")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt.get("best_state") or ckpt.get("model") or ckpt
    model = CNNLSTM(args.levels, args.time_steps, feats.shape[1])
    model.load_state_dict(state)
    model.eval()

    x = torch.from_numpy(feats[args.start : args.start + args.time_steps]).unsqueeze(0)
    b, t, c, levels = x.shape
    z = x.reshape(b * t, c, levels)
    with torch.no_grad():
        z = model.cnn[0](z)
        z = model.cnn[1](z)
        z = model.cnn[2](z)
        z = model.cnn[3](z)
    activation = z.abs().mean(dim=1).reshape(t, levels).numpy()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        path = out_dir / "cnn_activation.svg"
        write_heatmap_svg(
            path,
            activation,
            "Mean absolute CNN activation before pooling",
            ["Level 1", "", "", f"Level {args.levels}"],
            "Time step",
        )
        return path

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    im = ax.imshow(activation, aspect="auto", origin="lower", cmap="magma")
    ax.set_title("Mean absolute CNN activation before pooling")
    ax.set_xlabel("Book level")
    ax.set_ylabel("Time step")
    ax.set_xticks([0, args.levels - 1], ["Level 1", f"Level {args.levels}"])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Activation magnitude")

    path = out_dir / "cnn_activation.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    png_path, _rows, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed = (
        render_orderbook_heatmap(args, out_dir)
    )
    print(f"saved {png_path}")

    if args.gif:
        gif_path = render_gif(args, out_dir, bid_sz, ask_sz, bid_px, ask_px, mid, elapsed)
        print(f"saved {gif_path}")

    if args.surface:
        surface_path = render_depth_surface(args, out_dir)
        print(f"saved {surface_path}")

    if args.cnn:
        if not args.ckpt:
            raise ValueError("--cnn requires --ckpt")
        cnn_path = render_cnn_activation(args, out_dir)
        print(f"saved {cnn_path}")


if __name__ == "__main__":
    main()
