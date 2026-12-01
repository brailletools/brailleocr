"""
Python reader core: scale-normalized tiled detection and dot classification.

What is left of the original `pipeline.py` command-line reader (retired 2026-11-27, see
AUDIT.md; it is in git history). The reader that ships is the JavaScript one in js/src,
used by the web editor. This module exists for the two jobs that still need Python:

  - braille-research's experiments/label_tool.py and label_batch.py pre-fill a page with predictions, so a
    person only corrects them (needs the PyTorch detector and classifier);
  - js/test/fixtures/gen_detection_ref.py makes the reference outputs the JS tests compare
    against, and experiments/classifier_on_gt.py there loads the classifier from here.

It deliberately has no recovery stages (grid-fill, crop and pixel recovery guessed at
cells the detector had not found; every cell they added was invented, AUDIT.md / RESEARCH.md
Experiments 1, 5, 6), no contrast search, no spell-correction and no translation.

Detection goes through a temporary JPEG, exactly as the original did, so the JS parity
fixtures stay comparable. (A JPEG round trip loses about 1% of detections compared with
passing pixels directly; RESEARCH.md Experiments 2 and 3.)
"""
import itertools
import math
import os
import statistics
import tempfile

import PIL.Image

from dot_pattern_utils import MIN_NATIVE_TILE, TARGET_CELL_PX, TILE_SIZE, make_tile_boxes

LOW_CONF = 0.05                  # collect everything above this
HIGH_CONF = 0.30                 # reliable detections
CONTAINER_MIN_CANDIDATES = 3     # fewer detections than this are probably noise
NMS_IOU = 0.3                    # detector overlap threshold; same as js/src/detector.js
MAX_DET = 2000                   # most cells per detector call; same as js/src/detector.js
TILE_DEDUPE_IOU = 0.5            # merge threshold for cells seen in two overlapping tiles
RESIDUAL_OVERLAP_IOU = 0.15      # boxes still overlapping more than this are resolved by
ROW_BAND_FRAC = 0.55             # which one fits its row's grid; these three constants and
SLOT_FIT_TOLERANCE_FRAC = 0.25   # the functions using them mirror js/src/tiling.js
TILE_EDGE_MARGIN_FRAC = 0.05     # a cell touching the crop edge of a tile is only partly
                                 # seen (falsely narrow): drop it and rely on the
                                 # overlapping neighbour tile
CLASSIFIER_CROP_PAD = 0.10       # must match extract_crops.PADDING
PAD_GREY = (114, 114, 114)       # the detector letterbox's fill colour

# Braille dot layout:  dot1 dot4 / dot2 dot5 / dot3 dot6


def bits_to_braille(bits6: str) -> str:
    return chr(0x2800 + int(bits6[::-1], 2))


def yolo_class_to_bits6(model, cls):
    """A single-class (localization-only) detector's class name is not a dot pattern;
    the classifier supplies the pattern, so return a blank placeholder."""
    if len(model.names) == 1:
        return '000000'
    return model.names[int(cls)]


def run_detection(img, model, max_det):
    """Detect at LOW_CONF. Returns dicts with cx, cy, h, w, char, bits, conf, rescued."""
    fd, tmp_path = tempfile.mkstemp(suffix='.jpg')
    os.close(fd)
    try:
        img.save(tmp_path, quality=92)
        results = model(tmp_path, verbose=False, max_det=max_det, conf=LOW_CONF, iou=NMS_IOU)
    finally:
        os.unlink(tmp_path)
    cells = []
    if results[0].boxes is None:
        return cells
    for box, cls, conf in zip(results[0].boxes.xyxy, results[0].boxes.cls, results[0].boxes.conf):
        x1, y1, x2, y2 = box.tolist()
        bits6 = yolo_class_to_bits6(model, cls)
        cells.append({
            'cx': (x1 + x2) / 2, 'cy': (y1 + y2) / 2,
            'h': y2 - y1, 'w': x2 - x1,
            'char': bits_to_braille(bits6),
            'bits': bits6, 'conf': float(conf),
            'rescued': False,
        })
    return cells


def _cell_iou(a, b):
    ax0, ay0 = a['cx'] - a['w'] / 2, a['cy'] - a['h'] / 2
    ax1, ay1 = a['cx'] + a['w'] / 2, a['cy'] + a['h'] / 2
    bx0, by0 = b['cx'] - b['w'] / 2, b['cy'] - b['h'] / 2
    bx1, by1 = b['cx'] + b['w'] / 2, b['cy'] + b['h'] / 2
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a, area_b = (ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)
    return inter / (area_a + area_b - inter)


def _dedupe_cells(cells, iou_threshold=TILE_DEDUPE_IOU):
    """Collapse duplicate detections of one cell from overlapping tiles, keeping the
    more confident."""
    kept = []
    for c in sorted(cells, key=lambda c: c['conf'], reverse=True):
        if not any(_cell_iou(c, k) > iou_threshold for k in kept):
            kept.append(c)
    return kept


def _estimate_skew(cells):
    """The page's tilt in radians: the median direction from each cell to its nearest
    neighbour on the right. Mirrors js/src/lineLayout.js estimateSkew()."""
    angles = []
    for c in cells:
        offsets = [(o['cx'] - c['cx'], o['cy'] - c['cy']) for o in cells]
        right = [(dx, dy) for dx, dy in offsets if dx > 0 and abs(dy) <= 0.5 * dx]
        if right:
            dx, dy = min(right, key=lambda d: d[0] ** 2 + d[1] ** 2)
            angles.append(math.atan2(dy, dx))
    return statistics.median(angles) if angles else 0.0


def _pick_better_grid_fit(a, b, others, angle):
    """Of two boxes on one cell, the one on its row's grid, fitted from the reliable cells
    of that row. Returns None when neither is on it, so that both are kept. Mirrors
    js/src/tiling.js pickBetterGridFit(), which explains the choices."""
    def level(c):
        """(along the lines, across them)."""
        return (c['cx'] * math.cos(angle) + c['cy'] * math.sin(angle),
                c['cy'] * math.cos(angle) - c['cx'] * math.sin(angle))

    (ax, ay), (bx, by) = level(a), level(b)
    tolerance_y = max(a['h'], b['h']) * ROW_BAND_FRAC
    row = [level(c) for c in others if c['conf'] >= HIGH_CONF]
    row = sorted((p for p in row if abs(p[1] - (ay + by) / 2) < tolerance_y),
                 key=lambda p: p[0])
    if not row:
        return a if a['conf'] >= b['conf'] else b

    row_y = statistics.median(y for _, y in row)
    gaps = [q[0] - p[0] for p, q in zip(row, row[1:])]
    gap = statistics.median(gaps) if gaps else max(a['w'], b['w']) * 1.7
    if gap <= 0:                 # the row's cells are stacked: there is no grid to fit
        return None

    def slot(offset):
        return math.floor(offset / gap + 0.5)   # JavaScript's Math.round

    intercept = statistics.median(x - gap * slot(x - row[0][0]) for x, _ in row)

    def residual(x):
        return abs(x - (intercept + gap * slot(x - intercept)))

    res_a, res_b = residual(ax), residual(bx)
    fits_a = res_a <= gap * SLOT_FIT_TOLERANCE_FRAC
    fits_b = res_b <= gap * SLOT_FIT_TOLERANCE_FRAC
    if fits_a != fits_b:
        return a if fits_a else b
    if not fits_a:
        return None
    return a if res_a + abs(ay - row_y) <= res_b + abs(by - row_y) else b


def _overlapping_pairs(cells, iou_threshold):
    """(iou, i, j), i < j, for each pair overlapping by more than iou_threshold: highest
    first, equal ones in index order. Sweeps from left to right, so that only boxes sharing
    some width are compared. Mirrors js/src/tiling.js overlappingPairs()."""
    left = [c['cx'] - c['w'] / 2 for c in cells]
    order = sorted(range(len(cells)), key=left.__getitem__)
    pairs = []
    for k, first in enumerate(order):
        right = cells[first]['cx'] + cells[first]['w'] / 2
        for second in itertools.islice(order, k + 1, None):
            if left[second] >= right:
                break                       # every later box starts further right still
            i, j = sorted((first, second))
            overlap = _cell_iou(cells[i], cells[j])
            if overlap > iou_threshold:
                pairs.append((overlap, i, j))
    return sorted(pairs, key=lambda p: (-p[0], p[1], p[2]))


def resolve_overlaps(cells, iou_threshold=RESIDUAL_OVERLAP_IOU):
    """Drop one box of each residual overlapping pair, most overlapping first, by row-grid
    fit. Mirrors js/src/tiling.js resolveOverlaps()."""
    pairs = _overlapping_pairs(cells, iou_threshold)
    if not pairs:
        return list(cells)
    overlapped = {k for _, i, j in pairs for k in (i, j)}
    angle = _estimate_skew([c for k, c in enumerate(cells) if k not in overlapped])
    kept = dict(enumerate(cells))
    for _, i, j in pairs:
        if i not in kept or j not in kept:
            continue
        others = [c for k, c in kept.items() if k not in (i, j)]
        winner = _pick_better_grid_fit(kept[i], kept[j], others, angle)
        if winner is not None:
            del kept[j if winner is kept[i] else i]
    return list(kept.values())


def _detect_small_image(img, model, max_det, native_tile_size):
    """An image smaller than the tile size it was asked to be read at. The detector's
    letterbox would blow it up to fill 640, so its cells would arrive far larger than the
    detector learned. Scaling it by 640 / native_tile_size onto a 640 canvas gives the
    density a full tile would have. Mirrors js/src/tiling.js detectSmallImage()."""
    scale = TILE_SIZE / native_tile_size
    w, h = (max(1, min(TILE_SIZE, int(side * scale + 0.5))) for side in img.size)
    canvas = PIL.Image.new('RGB', (TILE_SIZE, TILE_SIZE), PAD_GREY)
    # Pillow averages over the source pixels when shrinking, so this does not alias; it is
    # not bit-identical to the JavaScript resize.
    canvas.paste(img.convert('RGB').resize((w, h), PIL.Image.Resampling.BILINEAR), (0, 0))
    cells = run_detection(canvas, model, max_det)
    sx, sy = w / img.width, h / img.height   # the real scale, after rounding
    for c in cells:
        c['cx'] /= sx
        c['w'] /= sx
        c['cy'] /= sy
        c['h'] /= sy
    return cells


def run_detection_tiled(img, model, max_det, native_tile_size):
    """Detect on overlapping native_tile_size tiles (a single call when the image fits
    in one), then resolve boxes that still overlap. See dot_pattern_utils for why the tile
    size is chosen the way it is."""
    boxes = make_tile_boxes(img.width, img.height, native_tile_size)
    if len(boxes) == 1:
        if native_tile_size > max(img.size):
            return resolve_overlaps(_detect_small_image(img, model, max_det, native_tile_size))
        return resolve_overlaps(run_detection(img, model, max_det))

    margin = native_tile_size * TILE_EDGE_MARGIN_FRAC
    all_cells = []
    for x0, y0, x1, y1 in boxes:
        tile_cells = run_detection(img.crop((x0, y0, x1, y1)), model, max_det)
        tw, th = x1 - x0, y1 - y0
        for c in tile_cells:
            lx0, ly0 = c['cx'] - c['w'] / 2, c['cy'] - c['h'] / 2
            lx1, ly1 = c['cx'] + c['w'] / 2, c['cy'] + c['h'] / 2
            if (lx0 < margin and x0 > 0) or (lx1 > tw - margin and x1 < img.width) or \
               (ly0 < margin and y0 > 0) or (ly1 > th - margin and y1 < img.height):
                continue
            c['cx'] += x0
            c['cy'] += y0
            all_cells.append(c)
    return resolve_overlaps(_dedupe_cells(all_cells))


def detect_scale_normalized(img, model, max_det=MAX_DET, target_cell_px=TARGET_CELL_PX):
    """Tile at the default size, measure the median cell width, and re-tile at the size
    that lands cells at target_cell_px if that differs by more than 50%. Returns every
    detection at or above LOW_CONF (filter on `conf` as needed), or [] if there are too
    few to size a tile from. Mirrors js/src/tiling.js detectScaleNormalized()."""
    cells = run_detection_tiled(img, model, max_det, TILE_SIZE)
    if len(cells) < CONTAINER_MIN_CANDIDATES:
        return []
    hi = [c for c in cells if c['conf'] >= HIGH_CONF]
    sample = hi if len(hi) >= CONTAINER_MIN_CANDIDATES else cells
    median_w = statistics.median(c['w'] for c in sample)
    native = max(MIN_NATIVE_TILE, round(median_w * TILE_SIZE / target_cell_px))
    if native / TILE_SIZE > 1.5 or native / TILE_SIZE < 0.67:
        return run_detection_tiled(img, model, max_det, native)
    return cells


def load_cell_classifier(model_path):
    """Load the MobileNetV2 dot classifier. Returns (model, device, transform)."""
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    device = (
        torch.device('mps') if torch.backends.mps.is_available() else
        torch.device('cuda') if torch.cuda.is_available() else
        torch.device('cpu')
    )
    net = models.mobilenet_v2(weights=None)
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, 6))
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return net, device, tf


def reclassify_cells(img, cells, clf, clf_device, clf_tf):
    """Replace each cell's bits/char with the classifier's, in one batched pass."""
    import torch

    active = [c for c in cells if not c.get('is_space')]
    if not active:
        return cells

    iw, ih = img.size
    crops = []
    for c in active:
        pad_x = c['w'] * CLASSIFIER_CROP_PAD
        pad_y = c['h'] * CLASSIFIER_CROP_PAD
        x0 = max(0, c['cx'] - c['w'] / 2 - pad_x)
        y0 = max(0, c['cy'] - c['h'] / 2 - pad_y)
        x1 = min(iw, c['cx'] + c['w'] / 2 + pad_x)
        y1 = min(ih, c['cy'] + c['h'] / 2 + pad_y)
        crops.append(clf_tf(img.crop((x0, y0, x1, y1)).convert('RGB')))

    with torch.no_grad():
        logits = clf(torch.stack(crops).to(clf_device))
        preds = (logits.sigmoid() > 0.5).cpu().numpy().astype(int)

    for cell, row in zip(active, preds):
        bits = ''.join(str(b) for b in row)
        cell['bits'] = bits
        cell['char'] = bits_to_braille(bits)
    return cells
