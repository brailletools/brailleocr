// Ports pipeline.py's tiling + scale-normalization logic — NOT contrast
// search, NOT the grid-fill/crop-recovery/gap-pixel-recovery rescue passes,
// which stay out of scope (see the module's accuracy-fix notes). Tiling
// itself is load-bearing, not an optional robustness enhancement: the
// detector was trained exclusively on tiles where cells land at
// TARGET_CELL_PX (see prepare_yolo_dataset.py), so feeding it a whole,
// untiled page directly puts cells far outside that training distribution —
// box *count* degrades gracefully but box *size* regression does not (see
// pipeline.py's own process_container() docstring, and the ~3x oversized
// boxes this produced before this module existed).

import { cropRgbHwc, scaleOntoCanvas } from './imageOps.js';
import { nms, iou } from './nms.js';
import { estimateSkew, levelPosition } from './lineLayout.js';

// Shared with prepare_yolo_dataset.py (see dot_pattern_utils.py) — the
// detector must be trained on tiles built the same way, or these two
// numbers drifting apart defeats the point.
export const TILE_SIZE = 640;
export const TARGET_CELL_PX = 30;
export const MIN_NATIVE_TILE = 100;
export const DEFAULT_TILE_OVERLAP_FRAC = 0.2;

export const HIGH_CONF = 0.3;
export const LOW_CONF = 0.05;
export const CONTAINER_MIN_CANDIDATES = 3;
export const TILE_DEDUPE_IOU = 0.5;
// Fraction of native tile size — a cell straddling a tile's own crop edge
// only gets a partial (truncated, falsely narrow) view; drop it and rely on
// the overlapping neighbor tile to detect that same cell away from its edge.
export const TILE_EDGE_MARGIN_FRAC = 0.05;
// Not from pipeline.py — a JS-side addition. Two detections of the same
// physical cell from overlapping tiles, each with a slightly different box
// estimate, can still overlap substantially below TILE_DEDUPE_IOU (0.5) and
// survive nms()'s dedup as a spurious near-duplicate pair. Anything above
// this looser threshold is treated as "likely the same cell" and resolved by
// resolveOverlaps() instead of being left as two competing detections.
export const RESIDUAL_OVERLAP_IOU = 0.15;
// Matches group_into_lines()'s row-band convention (pipeline.py:557-571):
// a cell within this fraction of the pair's own height counts as "the same
// row" for grid-fit purposes.
export const ROW_BAND_FRAC = 0.55;

function median(values) {
	const sorted = [...values].sort((a, b) => a - b);
	const mid = Math.floor(sorted.length / 2);
	return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Grid of [x0,y0,x1,y1] tiles covering (imgW, imgH), using tileSize native
 * pixels per tile with overlapFrac overlap. A single tile covering the whole
 * image if it already fits within tileSize. Direct port of
 * dot_pattern_utils.py's make_tile_boxes().
 */
export function makeTileBoxes(imgW, imgH, tileSize, overlapFrac = DEFAULT_TILE_OVERLAP_FRAC) {
	if (imgW <= tileSize && imgH <= tileSize) {
		return [[0, 0, imgW, imgH]];
	}

	const overlap = Math.round(tileSize * overlapFrac);
	const stride = Math.max(1, tileSize - overlap);

	const axisStarts = (dim) => {
		const starts = [];
		const maxStart = Math.max(dim - tileSize, 0);
		for (let x = 0; x <= maxStart; x += stride) starts.push(x);
		if (starts[starts.length - 1] + tileSize < dim) starts.push(dim - tileSize);
		return starts;
	};

	const xs = axisStarts(imgW);
	const ys = axisStarts(imgH);

	const boxes = [];
	for (const y of ys) {
		for (const x of xs) {
			boxes.push([x, y, Math.min(x + tileSize, imgW), Math.min(y + tileSize, imgH)]);
		}
	}
	return boxes;
}

// Reuses pipeline.py's own "reliable enough to fit a grid from" threshold
// (see its module docstring: cells >= HIGH_CONF are used to fit a per-row
// grid in grid_fill()) — a neighbor below this isn't trusted as grid context,
// even if it's the nearest one by position.
export const NEIGHBOR_QUALITY_CONF = HIGH_CONF;
// A candidate within this fraction of the row's typical gap from a predicted
// grid slot counts as "on the grid"; farther than that counts as off-grid.
// Not a threshold pipeline.py uses, tuned against real data.
export const SLOT_FIT_TOLERANCE_FRAC = 0.25;

/**
 * Given two candidates believed to be the same physical cell, picks whichever
 * actually sits on the row's established grid — checking each one
 * independently against a robust grid line, rather than requiring the whole
 * span between the pair's nearest neighbors to look clean.
 *
 * An earlier version required the nearest left/right neighbors to be spaced
 * apart by close to one cell-to-cell gap before trusting them at all, and
 * bailed out (left the pair unmerged) otherwise. That failed on real data: a
 * missing/undetected cell sitting elsewhere in that span (not adjacent to the
 * disputed pair at all) made the *whole* span look unreliable, even when one
 * candidate sat almost exactly on a clean grid slot relative to its own
 * immediate neighbor. Fitting one robust line across every quality neighbor
 * in the row (fixed slope = the row's typical gap; median-of-residuals
 * intercept, so no single neighbor's own position noise dominates) and
 * scoring each candidate's distance to its *nearest* predicted slot handles
 * this correctly: a real missing cell elsewhere in the row doesn't stop a
 * nearby candidate from being judged against the slot right next to it.
 *
 * Falls back to confidence only when there's no quality row context at all
 * (an isolated pair, or one surrounded only by low-confidence detections).
 * When neither candidate lands near a predicted grid slot, there's no
 * reliable evidence either way — deliberately returns null (leave both,
 * don't guess by confidence) rather than repeat that mistake.
 * @param {{cx:number,cy:number,w:number,h:number,conf:number}} a
 * @param {{cx:number,cy:number,w:number,h:number,conf:number}} b
 * @param {Array<{cx:number,cy:number,w:number,h:number,conf:number}>} others - every other cell, excluding a/b
 * @param {number} angle - the page tilt (radians); rows and the grid are fitted along it
 * @returns {object|null} the winning candidate, or null if not confidently resolvable
 */
function pickBetterGridFit(a, b, others, angle) {
	const levelA = levelPosition(a, angle);
	const levelB = levelPosition(b, angle);
	const midY = (levelA.y + levelB.y) / 2;
	const rowTolerance = Math.max(a.h, b.h) * ROW_BAND_FRAC;
	const qualityRow = others
		.filter((c) => c.conf >= NEIGHBOR_QUALITY_CONF)
		.map((c) => levelPosition(c, angle))
		.filter((p) => Math.abs(p.y - midY) < rowTolerance);

	if (qualityRow.length === 0) {
		return a.conf >= b.conf ? a : b;
	}

	const sortedRow = qualityRow.sort((p, q) => p.x - q.x);
	const rowY = median(sortedRow.map((p) => p.y));

	// Row-wide typical spacing, from every consecutive quality neighbor across
	// the whole row — doubles as the fixed slope for the grid line below.
	const allGaps = [];
	for (let k = 1; k < sortedRow.length; k++) allGaps.push(sortedRow[k].x - sortedRow[k - 1].x);
	const typicalGap = allGaps.length ? median(allGaps) : Math.max(a.w, b.w) * 1.7;
	// Most of the row sits at one x: there is no grid to fit.
	if (typicalGap <= 0) return null;

	// Robust local grid line: fixed slope = typicalGap, median-of-residuals
	// intercept across every quality neighbor in the row (anchored at the
	// leftmost one arbitrarily — any reference point gives the same line).
	const reference = sortedRow[0].x;
	const intercepts = sortedRow.map((p) => {
		const rank = Math.round((p.x - reference) / typicalGap);
		return p.x - typicalGap * rank;
	});
	const intercept = median(intercepts);

	const residual = (x) => {
		const rank = Math.round((x - intercept) / typicalGap);
		return Math.abs(x - (intercept + typicalGap * rank));
	};

	const tolerance = typicalGap * SLOT_FIT_TOLERANCE_FRAC;
	const residualA = residual(levelA.x);
	const residualB = residual(levelB.x);
	const fitsA = residualA <= tolerance;
	const fitsB = residualB <= tolerance;

	if (fitsA && !fitsB) return a;
	if (fitsB && !fitsA) return b;
	if (!fitsA && !fitsB) return null;

	// Both land on a grid slot (e.g. one is a clean duplicate of the other) —
	// prefer the tighter fit, then whichever is closer to the row's y-baseline.
	const scoreA = residualA + Math.abs(levelA.y - rowY);
	const scoreB = residualB + Math.abs(levelB.y - rowY);
	return scoreA <= scoreB ? a : b;
}

/**
 * Every pair of cells overlapping by more than iouThreshold, highest overlap first and
 * equal ones in index order. Sweeps from left to right, so that only boxes sharing some
 * width are compared.
 * @returns {Array<{overlap:number, i:number, j:number}>} with i < j, indices into cells
 */
function overlappingPairs(cells, iouThreshold) {
	const left = cells.map((c) => c.cx - c.w / 2);
	const order = cells.map((_, k) => k).sort((a, b) => left[a] - left[b]);
	const pairs = [];
	for (let k = 0; k < order.length; k++) {
		const first = order[k];
		const right = cells[first].cx + cells[first].w / 2;
		// every box after one starting past `right` starts further right still
		for (let m = k + 1; m < order.length && left[order[m]] < right; m++) {
			const i = Math.min(first, order[m]);
			const j = Math.max(first, order[m]);
			const overlap = iou(cells[i], cells[j]);
			if (overlap > iouThreshold) pairs.push({ overlap, i, j });
		}
	}
	return pairs.sort((p, q) => q.overlap - p.overlap || p.i - q.i || p.j - q.j);
}

/**
 * Resolves residual overlapping-candidate pairs that survive nms()'s
 * IoU-based dedup (see RESIDUAL_OVERLAP_IOU) by grid-fit rather than
 * confidence alone — see pickBetterGridFit(). Takes the pairs still above the
 * threshold from the highest IoU down and drops the worse-fitting box of each.
 * When pickBetterGridFit() can't confidently resolve a pair (returns null —
 * the local grid context itself is unreliable, most often because a
 * missing/undetected cell sits nearby too), that pair is left as-is rather
 * than merged by a guess.
 */
export function resolveOverlaps(cells, iouThreshold = RESIDUAL_OVERLAP_IOU) {
	const pairs = overlappingPairs(cells, iouThreshold);
	if (pairs.length === 0) return [...cells];
	// The page tilt, from the cells nothing overlaps: the direction between two boxes on one
	// cell says nothing about the direction of the lines.
	const overlapped = new Set(pairs.flatMap(({ i, j }) => [i, j]));
	const angle = estimateSkew(cells.filter((_, k) => !overlapped.has(k)));

	const dropped = new Set();
	for (const { i, j } of pairs) {
		if (dropped.has(i) || dropped.has(j)) continue;
		const others = cells.filter((_, k) => k !== i && k !== j && !dropped.has(k));
		const winner = pickBetterGridFit(cells[i], cells[j], others, angle);
		if (winner !== null) dropped.add(winner === cells[i] ? j : i);
	}

	return cells.filter((_, k) => !dropped.has(k));
}

/**
 * An image smaller than the tile size it was asked to be read at. A tile of native size L
 * is shown to the detector at 640/L of its native pixels; but the detector's own letterbox
 * scales whatever it is given to fit 640, so a small image would be blown up to 640 and its
 * cells would arrive far larger than the density the detector learned (cells of 170 px in a
 * 1000 px image reach it at 110 px, not 30). Scaling the image by 640/L and placing it on a
 * 640 canvas gives the detector exactly the density a full tile would have.
 */
async function detectSmallImage(detector, rgbHwc, imgW, imgH, nativeTileSize, opts) {
	const canvas = scaleOntoCanvas(rgbHwc, imgW, imgH, 640 / nativeTileSize);
	const cells = await detector.detect(canvas.data, canvas.w, canvas.h, opts);
	return cells.map((c) => ({
		...c,
		cx: c.cx / canvas.scaleX,
		cy: c.cy / canvas.scaleY,
		w: c.w / canvas.scaleX,
		h: c.h / canvas.scaleY
	}));
}

/**
 * Direct port of pipeline.py's run_detection_tiled(): tiles the image at
 * nativeTileSize, runs `detector` on each tile (its own internal letterbox +
 * NMS already matches ultralytics' per-call behavior — see detector.js), drops
 * cells truncated by an *internal* tile edge, offsets survivors back to
 * full-image coordinates, then dedupes across tile-overlap zones by reusing
 * the same nms() this package already uses for within-tile NMS, just at a
 * different (looser) threshold — this is the same operation pipeline.py's
 * _dedupe_cells() performs, not a different algorithm. An image that fits in
 * one tile needs none of that. In both cases a final
 * resolveOverlaps() pass (not from pipeline.py) then cleans up residual
 * near-duplicate pairs nms() didn't merge, by a robust multi-neighbor grid
 * fit rather than confidence alone or a single nearest neighbor — see
 * pickBetterGridFit()'s doc comment for the two real bugs earlier, cruder
 * versions of this hit on real data (an ungated gap could imply the wrong
 * number of cell-slots; a single trusted neighbor could itself be
 * mispositioned) and how each is addressed.
 * @param {import('./detector.js').CellDetector} detector
 * @param {Float32Array} rgbHwc - HWC RGB, values 0-255, full (untiled) image
 * @returns {Promise<Array<{cx: number, cy: number, w: number, h: number, conf: number}>>}
 */
export async function detectTiled(detector, rgbHwc, imgW, imgH, nativeTileSize, opts = {}) {
	const boxes = makeTileBoxes(imgW, imgH, nativeTileSize);
	if (boxes.length === 1) {
		// Nothing to merge between tiles, but the detector's own NMS leaves the same
		// residual overlapping pairs on one tile as on many.
		const cells =
			nativeTileSize > Math.max(imgW, imgH)
				? await detectSmallImage(detector, rgbHwc, imgW, imgH, nativeTileSize, opts)
				: await detector.detect(rgbHwc, imgW, imgH, opts);
		return resolveOverlaps(cells);
	}

	const margin = nativeTileSize * TILE_EDGE_MARGIN_FRAC;
	const allCells = [];

	for (const [x0, y0, x1, y1] of boxes) {
		const tile = cropRgbHwc(rgbHwc, imgW, imgH, x0, y0, x1, y1);
		const tileCells = await detector.detect(tile.data, tile.w, tile.h, opts);
		const tw = x1 - x0;
		const th = y1 - y0;

		for (const c of tileCells) {
			const lx0 = c.cx - c.w / 2;
			const ly0 = c.cy - c.h / 2;
			const lx1 = c.cx + c.w / 2;
			const ly1 = c.cy + c.h / 2;
			const truncatedByInternalEdge =
				(lx0 < margin && x0 > 0) ||
				(lx1 > tw - margin && x1 < imgW) ||
				(ly0 < margin && y0 > 0) ||
				(ly1 > th - margin && y1 < imgH);
			if (truncatedByInternalEdge) continue;

			allCells.push({ ...c, cx: c.cx + x0, cy: c.cy + y0 });
		}
	}

	const deduped = nms(allCells, TILE_DEDUPE_IOU, Infinity);
	return resolveOverlaps(deduped);
}

/**
 * Direct port of pipeline.py's process_container() normalize_scale branch
 * (contrast search and the grid-fill/crop-recovery/gap-pixel-recovery rescue
 * passes are out of scope — see this module's header comment). Bootstraps
 * from a first pass tiled at the plain TILE_SIZE default — always closer to
 * TARGET_CELL_PX than a whole untiled page, so the same specialized model
 * measures cell size reliably enough there — and only re-tiles at a refined
 * size if that measurement says it matters (more than 50% off either way).
 * @param {import('./detector.js').CellDetector} detector
 * @param {Float32Array} rgbHwc - HWC RGB, values 0-255, full (untiled) image
 * @param {{targetCellPx?: number}} [opts] - plus the detector's own options. targetCellPx is
 *   the box width the detector was trained to see; it defaults to TARGET_CELL_PX and only
 *   differs for a model trained with another value.
 */
export async function detectScaleNormalized(detector, rgbHwc, imgW, imgH, opts = {}) {
	const initialCells = await detectTiled(detector, rgbHwc, imgW, imgH, TILE_SIZE, opts);
	if (initialCells.length < CONTAINER_MIN_CANDIDATES) {
		// Too few candidates to trust a median-width estimate from — return
		// what little was found rather than refine tiling from noise.
		return initialCells;
	}

	const highConf = initialCells.filter((c) => c.conf >= HIGH_CONF);
	const sizeSample = highConf.length >= CONTAINER_MIN_CANDIDATES ? highConf : initialCells;
	const medianW = median(sizeSample.map((c) => c.w));
	// A tile of native size L resized to TILE_SIZE for the model scales a
	// cell by TILE_SIZE/L; solving medianW * TILE_SIZE/L = TARGET_CELL_PX
	// for L gives this.
	const targetCellPx = opts.targetCellPx ?? TARGET_CELL_PX;
	const nativeTileSize = Math.max(MIN_NATIVE_TILE, Math.round((medianW * TILE_SIZE) / targetCellPx));

	const ratio = nativeTileSize / TILE_SIZE;
	if (ratio > 1.5 || ratio < 0.67) {
		return detectTiled(detector, rgbHwc, imgW, imgH, nativeTileSize, opts);
	}
	return initialCells;
}
