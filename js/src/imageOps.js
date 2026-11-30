// Pure-JS, platform-agnostic image ops (no Canvas/DOM, no Node-only libs) so
// the exact same code path runs in the browser and in Node test harnesses.
// Deliberately reimplements cv2.resize(INTER_LINEAR)'s half-pixel-center
// bilinear algorithm rather than relying on Canvas's drawImage scaling —
// browsers' built-in image smoothing does not match cv2's resampling closely
// enough to reproduce ultralytics' letterbox output, which the detector was
// trained/tuned against.

/**
 * Bilinear resize matching cv2.resize(INTER_LINEAR)'s half-pixel-center
 * sampling convention: output pixel x maps to input coordinate
 * (x + 0.5) * scale - 0.5, clamped to the source bounds.
 * @param {Float32Array} src - HWC, values 0-255
 */
export function bilinearResize(src, srcW, srcH, dstW, dstH, channels) {
	const dst = new Float32Array(dstW * dstH * channels);
	const scaleX = srcW / dstW;
	const scaleY = srcH / dstH;

	for (let dy = 0; dy < dstH; dy++) {
		const sy = Math.min(Math.max((dy + 0.5) * scaleY - 0.5, 0), srcH - 1);
		const y0 = Math.floor(sy);
		const y1 = Math.min(y0 + 1, srcH - 1);
		const wy = sy - y0;

		for (let dx = 0; dx < dstW; dx++) {
			const sx = Math.min(Math.max((dx + 0.5) * scaleX - 0.5, 0), srcW - 1);
			const x0 = Math.floor(sx);
			const x1 = Math.min(x0 + 1, srcW - 1);
			const wx = sx - x0;

			const rowY0 = y0 * srcW;
			const rowY1 = y1 * srcW;
			const dstBase = (dy * dstW + dx) * channels;

			for (let c = 0; c < channels; c++) {
				const v00 = src[(rowY0 + x0) * channels + c];
				const v01 = src[(rowY0 + x1) * channels + c];
				const v10 = src[(rowY1 + x0) * channels + c];
				const v11 = src[(rowY1 + x1) * channels + c];
				const top = v00 + (v01 - v00) * wx;
				const bot = v10 + (v11 - v10) * wx;
				dst[dstBase + c] = top + (bot - top) * wy;
			}
		}
	}
	return dst;
}

/**
 * For each output pixel along one axis: the first source pixel it reads and the weights of
 * the pixels from there. A triangle filter as wide as the shrink factor (1 when enlarging).
 */
function triangleWeights(srcLen, dstLen) {
	const scale = srcLen / dstLen;
	const radius = Math.max(scale, 1);
	return Array.from({ length: dstLen }, (_, d) => {
		const center = (d + 0.5) * scale;
		const first = Math.max(0, Math.floor(center - radius + 0.5));
		const end = Math.min(srcLen, Math.floor(center + radius + 0.5));
		const weights = [];
		for (let s = first; s < end; s++) {
			weights.push(Math.max(0, 1 - Math.abs((s + 0.5 - center) / radius)));
		}
		const sum = weights.reduce((a, b) => a + b, 0);
		return { first, weights: weights.map((w) => w / sum) };
	});
}

/**
 * Anti-aliased bilinear resize, as Pillow's Image.resize(BILINEAR) does it: when shrinking,
 * every source pixel under an output pixel contributes. This is how the classifier's crops
 * are resized in training and in reader.py. Not rounded to whole pixel values, so results
 * differ from Pillow's by up to about one level in 255.
 * @param {Float32Array} src - HWC, values 0-255
 */
export function antialiasedResize(src, srcW, srcH, dstW, dstH, channels) {
	const columns = triangleWeights(srcW, dstW);
	const rows = triangleWeights(srcH, dstH);

	// Across first, then down.
	const across = new Float32Array(dstW * srcH * channels);
	for (let y = 0; y < srcH; y++) {
		for (let x = 0; x < dstW; x++) {
			const { first, weights } = columns[x];
			for (let c = 0; c < channels; c++) {
				let sum = 0;
				for (let i = 0; i < weights.length; i++) {
					sum += weights[i] * src[(y * srcW + first + i) * channels + c];
				}
				across[(y * dstW + x) * channels + c] = sum;
			}
		}
	}
	const dst = new Float32Array(dstW * dstH * channels);
	for (let y = 0; y < dstH; y++) {
		const { first, weights } = rows[y];
		for (let x = 0; x < dstW * channels; x++) {
			let sum = 0;
			for (let i = 0; i < weights.length; i++) {
				sum += weights[i] * across[(first + i) * dstW * channels + x];
			}
			dst[y * dstW * channels + x] = sum;
		}
	}
	return dst;
}

/**
 * Replicates ultralytics' LetterBox(new_shape, auto=True, stride=32,
 * scaleup=True): resize preserving aspect ratio so the image fits within
 * new_shape, then pad only up to the nearest stride multiple (not all the
 * way to a fixed square) with grey (114,114,114) — see brailleocr's
 * export_onnx.py / scoping notes for why this matters: a fixed-shape
 * letterbox silently changes detection counts relative to the .pt model.
 *
 * @param {Float32Array} src - HWC RGB, values 0-255
 * @returns {{data: Float32Array, w: number, h: number, padLeft: number, padTop: number, scale: number}}
 */
export function letterbox(src, srcW, srcH, newW = 640, newH = 640, stride = 32, padValue = 114) {
	const r = Math.min(newH / srcH, newW / srcW);
	const unpadW = Math.round(srcW * r);
	const unpadH = Math.round(srcH * r);

	let dw = newW - unpadW;
	let dh = newH - unpadH;
	dw = dw % stride;
	dh = dh % stride;
	dw /= 2;
	dh /= 2;

	const resized = bilinearResize(src, srcW, srcH, unpadW, unpadH, 3);

	const outW = unpadW + Math.round(dw - 0.1) + Math.round(dw + 0.1);
	const outH = unpadH + Math.round(dh - 0.1) + Math.round(dh + 0.1);
	const padLeft = Math.round(dw - 0.1);
	const padTop = Math.round(dh - 0.1);

	const out = new Float32Array(outW * outH * 3).fill(padValue);
	for (let y = 0; y < unpadH; y++) {
		const srcRow = y * unpadW * 3;
		const dstRow = (y + padTop) * outW * 3 + padLeft * 3;
		out.set(resized.subarray(srcRow, srcRow + unpadW * 3), dstRow);
	}

	return { data: out, w: outW, h: outH, padLeft, padTop, scale: r };
}

/**
 * Raw HWC sub-region copy (no resize/normalize) -- used by tiling.js to crop
 * a tile out of a full page before running the detector on it. Bounds are
 * clamped the same way classifier.js's _cropAndResize() clamps its padded
 * crop: x0/y0 to the last valid pixel index (not just >= 0), x1/y1 derived
 * to always be strictly greater, so a caller-supplied box that runs to or
 * past the image edge can never produce an out-of-bounds read.
 * @param {Float32Array} rgbHwc - HWC RGB, values 0-255
 * @returns {{data: Float32Array, w: number, h: number}}
 */
export function cropRgbHwc(rgbHwc, imgW, imgH, x0, y0, x1, y1) {
	const cx0 = Math.min(imgW - 1, Math.max(0, Math.round(x0)));
	const cy0 = Math.min(imgH - 1, Math.max(0, Math.round(y0)));
	const cx1 = Math.max(cx0 + 1, Math.min(imgW, Math.round(x1)));
	const cy1 = Math.max(cy0 + 1, Math.min(imgH, Math.round(y1)));
	const w = cx1 - cx0;
	const h = cy1 - cy0;

	const out = new Float32Array(w * h * 3);
	for (let y = 0; y < h; y++) {
		const srcRow = (cy0 + y) * imgW * 3 + cx0 * 3;
		const dstRow = y * w * 3;
		out.set(rgbHwc.subarray(srcRow, srcRow + w * 3), dstRow);
	}
	return { data: out, w, h };
}

/** HWC Float32Array (0-255) -> CHW Float32Array (0-1), NCHW batch of 1. */
export function hwcToChwNormalized(hwc, w, h) {
	const chw = new Float32Array(3 * w * h);
	const plane = w * h;
	for (let i = 0; i < plane; i++) {
		chw[i] = hwc[i * 3] / 255;
		chw[plane + i] = hwc[i * 3 + 1] / 255;
		chw[2 * plane + i] = hwc[i * 3 + 2] / 255;
	}
	return chw;
}

/**
 * Average-pools by an integer factor. Used before shrinking by a large ratio: a plain
 * bilinear resize samples only a few source pixels per output pixel and aliases badly.
 * @param {Float32Array} src - HWC, 0-255
 */
export function boxDownscale(src, srcW, srcH, k, channels = 3) {
	if (k <= 1) return { data: src, w: srcW, h: srcH };
	const w = Math.floor(srcW / k);
	const h = Math.floor(srcH / k);
	const out = new Float32Array(w * h * channels);
	const inv = 1 / (k * k);
	for (let y = 0; y < h; y++) {
		for (let x = 0; x < w; x++) {
			for (let c = 0; c < channels; c++) {
				let sum = 0;
				for (let dy = 0; dy < k; dy++) {
					const row = ((y * k + dy) * srcW + x * k) * channels + c;
					for (let dx = 0; dx < k; dx++) sum += src[row + dx * channels];
				}
				out[(y * w + x) * channels + c] = sum * inv;
			}
		}
	}
	return { data: out, w, h };
}

/**
 * Puts an image, scaled by `scale`, in the top-left corner of a size x size canvas filled
 * with the detector's pad grey, so that a letterbox of the canvas changes nothing. This is
 * how an image smaller than a tile is shown to the detector at the scale the tile would
 * have given it (see tiling.js detectTiled).
 * @returns {{data: Float32Array, w: number, h: number, scaleX: number, scaleY: number}}
 *   scaleX/scaleY: canvas pixels per source pixel (the real scale after rounding)
 */
export function scaleOntoCanvas(src, srcW, srcH, scale, size = 640, padValue = 114) {
	let data = src;
	let w = srcW;
	let h = srcH;
	if (scale < 0.5) {
		const k = Math.min(Math.floor(1 / scale), srcW, srcH);
		({ data, w, h } = boxDownscale(src, srcW, srcH, k));
	}
	const outW = Math.max(1, Math.min(size, Math.round(srcW * scale)));
	const outH = Math.max(1, Math.min(size, Math.round(srcH * scale)));
	const resized = bilinearResize(data, w, h, outW, outH, 3);
	const canvas = new Float32Array(size * size * 3).fill(padValue);
	for (let y = 0; y < outH; y++) {
		canvas.set(resized.subarray(y * outW * 3, (y + 1) * outW * 3), y * size * 3);
	}
	return { data: canvas, w: size, h: size, scaleX: outW / srcW, scaleY: outH / srcH };
}

