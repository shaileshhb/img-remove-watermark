"""Batch-remove the race-photo watermark or inpaint a supplied mask."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# The repeat distances measured on the supplied photos, in pixels.
WATERMARK_PERIODS = {
    (1200, 798): (417.40, 309.24),
    (1200, 800): (417.40, 309.24),
    (800, 1200): (280.71, 207.86),
}


def detect_watermark(mean_gray, period_x, period_y):
    """Find strokes that repeat at the measured spacing across the batch."""
    height, width = mean_gray.shape
    tile_width, tile_height = round(period_x), round(period_y)
    tile_y, tile_x = np.mgrid[:tile_height, :tile_width].astype(np.float32)
    tile_x *= period_x / tile_width
    tile_y *= period_y / tile_height

    background = cv2.GaussianBlur(mean_gray, (0, 0), 10)
    contrast = (mean_gray - background) / np.maximum(255 - background, 45)
    tiles = []
    for offset_y in range(0, height, tile_height):
        for offset_x in range(0, width, tile_width):
            tiles.append(cv2.remap(
                contrast,
                tile_x + (offset_x // tile_width) * period_x,
                tile_y + (offset_y // tile_height) * period_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            ))
    tile = np.nanmean(tiles, axis=0)

    # Wrap the tile so its edges are detected the same way as its interior.
    padded = cv2.copyMakeBorder(tile, 16, 16, 16, 16, cv2.BORDER_WRAP)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    baseline = cv2.morphologyEx(padded, cv2.MORPH_OPEN, kernel)
    strokes = (padded - baseline)[16:-16, 16:-16]

    y, x = np.mgrid[:height, :width].astype(np.float32)
    repeated = cv2.remap(
        strokes, x * (tile_width / period_x), y * (tile_height / period_y),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP,
    )
    mask = np.uint8(repeated > 0.055)
    if np.count_nonzero(strokes > 0.2) < strokes.size * 0.01:
        raise ValueError("no matching repeating watermark found")
    margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.dilate(mask, margin)


def restore_translucent_overlay(image, opacity, chroma_opacity):
    # A white overlay adds luminance and attenuates color. Undo both on
    # the original pixels so edges underneath the lettering retain detail.
    restored = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2YCrCb)
    restored[..., 0] = (restored[..., 0] - opacity) / (1 - opacity)
    restored[..., 1:] = 0.5 + (restored[..., 1:] - 0.5) / (1 - chroma_opacity[..., None])
    color = cv2.cvtColor(restored, cv2.COLOR_YCrCb2BGR)
    color = np.uint8(np.rint(np.clip(color, 0, 1) * 255))
    unaffected = (opacity == 0) & (chroma_opacity == 0)
    color[unaffected] = image[unaffected]
    return color


def watermark_reference(shape, totals, groups):
    # Both portrait widths have the same overlay origin and spacing.
    # Pool the shared columns to reduce the influence of individual photos.
    total = totals[shape].copy()
    count = np.full(shape[1], len(groups[shape]), dtype=np.float32)
    if shape[0] == 1200:
        other_shape = (1200, 800 if shape[1] == 798 else 798)
        if other_shape in totals:
            overlap = min(shape[1], other_shape[1])
            total[:, :overlap] += totals[other_shape][:, :overlap]
            count[:overlap] += len(groups[other_shape])
    if count[0] < 3:
        raise ValueError("automatic mode needs at least three matching race photos")
    return total / count


def save_image(destination, image):
    extension = destination.suffix.lower()
    parameters = [cv2.IMWRITE_JPEG_QUALITY, 98] if extension in {".jpg", ".jpeg"} else []
    success, encoded = cv2.imencode(extension, image, parameters)
    if not success:
        raise ValueError("could not encode the output image")
    # Publish a complete file without overwriting existing results.
    with NamedTemporaryFile(dir=destination.parent) as temporary:
        temporary.write(encoded.tobytes())
        temporary.flush()
        os.link(temporary.name, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path("images"),
                        help="a JPG/PNG image or a folder of JPG/PNG images (default: images)")
    parser.add_argument("output", nargs="?", type=Path, default=Path("restored"),
                        help="the destination folder (default: restored)")
    parser.add_argument("--mask", type=Path,
                        help="a same-size grayscale mask with white over the watermark "
                             "and black elsewhere, for images with a different watermark")
    parser.add_argument("--png", action="store_true",
                        help="save lossless PNGs")
    args = parser.parse_args()

    if args.source.is_dir():
        candidates = sorted(args.source.iterdir())
    elif args.source.is_file():
        candidates = [args.source]
    else:
        parser.error(f"input does not exist: {args.source}")
    source_folder = args.source if args.source.is_dir() else args.source.parent
    if source_folder.resolve() == args.output.resolve():
        parser.error("choose a separate output folder")

    mask = None
    if args.mask is not None:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None or not np.any(mask) or np.all(mask):
            parser.error("the mask must contain both marked and unmarked pixels")
    paths = [
        path for path in candidates
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and (args.mask is None or path.resolve() != args.mask.resolve())
    ]
    if not paths:
        parser.error("no JPG or PNG images found")

    groups = defaultdict(list)
    totals = {}
    failed = 0
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8:
            print(f"{path.name}: expected a readable 8-bit JPG or PNG", file=sys.stderr)
            failed += 1
            continue
        shape = image.shape[:2]
        groups[shape].append(path)
        if mask is None and shape in WATERMARK_PERIODS:
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if shape not in totals:
                totals[shape] = gray.astype(np.float32)
            else:
                totals[shape] += gray

    destinations = {
        path: args.output / (path.with_suffix(".png").name if args.png else path.name)
        for path in paths
    }
    if len(set(destinations.values())) != len(destinations):
        parser.error("output filenames collide; rename the conflicting inputs or omit --png")
    args.output.mkdir(parents=True, exist_ok=True)
    written = existing = 0
    for shape, group in groups.items():
        group_mask = mask
        if all(destinations[path].is_file() for path in group):
            existing += len(group)
            continue
        try:
            if mask is None:
                if shape not in WATERMARK_PERIODS:
                    raise ValueError("unsupported dimensions for automatic mode; use --mask")
                mean_gray = watermark_reference(shape, totals, groups)
                group_mask = detect_watermark(mean_gray, *WATERMARK_PERIODS[shape])
                background = cv2.inpaint(mean_gray, group_mask, 4, cv2.INPAINT_NS)
                opacity = np.clip((mean_gray - background) / np.maximum(255 - background, 40),
                                  -0.10, 0.90)
                # The source JPEGs store color at half the luminance resolution.
                # Apply their chroma sampling to the overlay estimate as well.
                height, width = shape
                half_opacity = cv2.resize(opacity, (width // 2, height // 2),
                                          interpolation=cv2.INTER_AREA)
                jpeg_chroma_opacity = cv2.resize(half_opacity, (width, height),
                                                 interpolation=cv2.INTER_LINEAR)
            elif mask.shape != shape:
                raise ValueError("the mask and image sizes differ")
        except ValueError as error:
            print(f"{len(group)} image(s) at {shape[1]}×{shape[0]}: {error}", file=sys.stderr)
            failed += len(group)
            continue

        for path in group:
            destination = destinations[path]
            if destination.is_file():
                existing += 1
                continue
            try:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None or image.shape[:2] != shape:
                    raise ValueError("the input changed during processing")
                grayscale = image.ndim == 2
                color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if grayscale else image[..., :3]
                if mask is None:
                    chroma_opacity = (
                        jpeg_chroma_opacity if path.suffix.lower() in {".jpg", ".jpeg"} else opacity
                    )
                    restored = restore_translucent_overlay(color, opacity, chroma_opacity)
                else:
                    restored = cv2.inpaint(color, group_mask, 4, cv2.INPAINT_NS)
                if grayscale:
                    restored = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
                elif image.shape[2] == 4:
                    restored = np.dstack((restored, image[..., 3]))
                save_image(destination, restored)
                written += 1
            except FileExistsError:
                existing += 1
            except (ValueError, OSError, cv2.error) as error:
                print(f"{path.name}: {error}", file=sys.stderr)
                failed += 1

    print(f"Saved {written}, already present {existing}, failed {failed}. Output: {args.output}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
