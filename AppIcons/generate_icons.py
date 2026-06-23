#!/usr/bin/env python3
"""Generate .icns icons for all three SCG apps using Pillow + iconutil."""

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent

# ── Icon designs ─────────────────────────────────────────────────────────────

def make_acquisition_icon(size):
    """SCG Acquisition: a waveform / pulse line on a dark background."""
    img = Image.new("RGBA", (size, size), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    # Draw a subtle grid
    for i in range(0, size, size // 8):
        draw.line([(0, i), (size, i)], fill=(30, 50, 80, 60), width=1)
        draw.line([(i, 0), (i, size)], fill=(30, 50, 80, 60), width=1)
    # Draw a sine-like waveform
    cx, cy = size // 2, size // 2
    amp = size * 0.3
    points = []
    for x in range(0, size, 2):
        phase = (x / size) * 4 * 3.14159
        y = cy + amp * __import__("math").sin(phase) * 0.5
        # Add sharper peaks for SCG-like look
        y = cy + amp * (__import__("math").sin(phase) + 0.3 * __import__("math").sin(phase * 2)) * 0.4
        points.append((x, y))
    # Draw the waveform with a glow effect
    for offset in range(3, 0, -1):
        glow_points = [(x, y + offset) for x, y in points]
        draw.line(glow_points, fill=(0, 150, 255, 40 * offset), width=3)
    draw.line(points, fill=(0, 180, 255, 255), width=3)
    # Draw a small heart shape in the corner
    hs = size // 8
    hx, hy = size - hs * 2, hs * 2
    draw.ellipse([hx - hs, hy - hs, hx, hy], fill=(255, 80, 80, 200))
    draw.ellipse([hx, hy - hs, hx + hs, hy], fill=(255, 80, 80, 200))
    draw.polygon([(hx - hs - 1, hy + 1), (hx + hs + 1, hy + 1), (hx, hy + hs)], fill=(255, 80, 80, 200))
    return img


def make_trainer_icon(size):
    """HVDNet Trainer: a brain/network node graph."""
    img = Image.new("RGBA", (size, size), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    # Neural network nodes and connections
    layers = [
        size * 0.15,
        size * 0.35,
        size * 0.55,
        size * 0.75,
        size * 0.9,
    ]
    nodes_per_layer = [3, 5, 4, 5, 3]
    colors = [
        (0, 180, 255),
        (0, 210, 150),
        (255, 200, 50),
        (255, 100, 100),
        (180, 100, 255),
    ]
    positions = {}
    for li, (lx, nn) in enumerate(zip(layers, nodes_per_layer)):
        for ni in range(nn):
            ny = size * (0.2 + 0.6 * ni / (nn - 1)) if nn > 1 else size * 0.5
            positions[(li, ni)] = (lx, ny)
    # Draw connections
    for li in range(len(layers) - 1):
        for ni in range(nodes_per_layer[li]):
            for nk in range(nodes_per_layer[li + 1]):
                x1, y1 = positions[(li, ni)]
                x2, y2 = positions[(li + 1, nk)]
                draw.line([(x1, y1), (x2, y2)], fill=(60, 80, 120, 80), width=1)
    # Draw nodes
    for li, (lx, nn) in enumerate(zip(layers, nodes_per_layer)):
        for ni in range(nn):
            x, y = positions[(li, ni)]
            r = size * 0.025
            c = colors[li]
            # Glow
            draw.ellipse([x - r * 2, y - r * 2, x + r * 2, y + r * 2], fill=(*c, 40))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(*c, 220))
    return img


def make_inference_icon(size):
    """HVDNet Inference: a magnifying glass over a signal."""
    img = Image.new("RGBA", (size, size), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    # Magnifying glass circle
    cx, cy = size * 0.35, size * 0.35
    r = size * 0.25
    # Glass body
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(0, 180, 255, 180), width=4)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 100, 200, 30))
    # Handle
    hx1, hy1 = cx + r * 0.7, cy + r * 0.7
    hx2, hy2 = size * 0.8, size * 0.8
    draw.line([(hx1, hy1), (hx2, hy2)], fill=(0, 180, 255, 180), width=5)
    # Signal inside the glass
    signal_points = []
    for x in range(int(cx - r * 0.7), int(cx + r * 0.7), 2):
        rel = (x - (cx - r * 0.7)) / (r * 1.4)
        y = cy + r * 0.3 * __import__("math").sin(rel * 4 * 3.14159) * 0.5
        signal_points.append((x, y))
    draw.line(signal_points, fill=(0, 255, 180, 200), width=2)
    # Small checkmark
    draw.line([(size * 0.75, size * 0.7), (size * 0.78, size * 0.77), (size * 0.85, size * 0.65)],
              fill=(0, 220, 100, 220), width=3)
    return img


# ── Build .iconset → .icns ───────────────────────────────────────────────────

def build_icns(name, make_fn):
    """Generate an .icns file for the given icon maker function."""
    iconset = HERE / f"{name}.iconset"
    iconset.mkdir(exist_ok=True)

    sizes = {
        "16x16": 16,
        "16x16@2x": 32,
        "32x32": 32,
        "32x32@2x": 64,
        "128x128": 128,
        "128x128@2x": 256,
        "256x256": 256,
        "256x256@2x": 512,
        "512x512": 512,
        "512x512@2x": 1024,
    }

    for suffix, px in sizes.items():
        img = make_fn(px)
        filename = f"icon_{suffix}.png"
        img.save(iconset / filename)

    icns_path = HERE / f"{name}.icns"
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)],
        check=True,
    )

    # Cleanup iconset folder
    for f in iconset.iterdir():
        f.unlink()
    iconset.rmdir()

    print(f"✅ Created {icns_path}  ({icns_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build_icns("data_acquisition", make_acquisition_icon)
    build_icns("hv_dnet_trainer", make_trainer_icon)
    build_icns("hv_dnet_inference", make_inference_icon)
    print("\nAll icons generated successfully.")
