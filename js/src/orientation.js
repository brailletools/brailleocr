// Reads a page at the turn the caller asks for.
//
// The detector and classifier were only trained on upright pages, so a sideways or
// upside-down photo reads as nonsense. Which way up a photo is, is left to the user: the
// automatic search this module used to hold turned pages the wrong way (it chose the
// direction from how often each dot row is used, which did not carry over to retrained
// models) and read most photos several times to do it.

import { detectScaleNormalized } from './tiling.js';

/**
 * Turns an image clockwise by a quarter-turn multiple.
 * @param {{rgb: Float32Array, width: number, height: number}} image - HWC RGB
 * @param {0|90|180|270} degrees
 * @returns {{rgb: Float32Array, width: number, height: number}}
 */
export function rotateImage(image, degrees) {
	const { rgb, width, height } = image;
	if (![0, 90, 180, 270].includes(degrees)) {
		throw new Error(`rotation must be 0, 90, 180 or 270 degrees, not ${degrees}`);
	}
	if (degrees === 0) return image;

	const outW = degrees === 180 ? width : height;
	const outH = degrees === 180 ? height : width;
	const out = new Float32Array(rgb.length);
	for (let y = 0; y < height; y++) {
		for (let x = 0; x < width; x++) {
			let dx, dy;
			if (degrees === 90) {
				dx = height - 1 - y;
				dy = x;
			} else if (degrees === 180) {
				dx = width - 1 - x;
				dy = height - 1 - y;
			} else {
				dx = y;
				dy = width - 1 - x;
			}
			const src = (y * width + x) * 3;
			const dst = (dy * outW + dx) * 3;
			out[dst] = rgb[src];
			out[dst + 1] = rgb[src + 1];
			out[dst + 2] = rgb[src + 2];
		}
	}
	return { rgb: out, width: outW, height: outH };
}

/**
 * Turns the image as asked, then detects and classifies its cells.
 *
 * @param {import('./detector.js').CellDetector} detector
 * @param {import('./classifier.js').CellClassifier} classifier
 * @param {{rgb: Float32Array, width: number, height: number}} image
 * @param {{rotation?: 0|90|180|270, confThreshold?: number, targetCellPx?: number,
 *          onStage?: (stage: 'detecting'|'classifying') => void}} [opts] - rotation is the
 *   clockwise turn to apply first (default 0: read the photo as taken)
 * @returns {Promise<{rotation: 0|90|180|270,
 *          cells: Array<{cx:number, cy:number, w:number, h:number, conf:number, bits:string}>}>}
 *   Cell coordinates are in the turned image.
 */
export async function readPage(detector, classifier, image, opts = {}) {
	const { rotation = 0, onStage, ...detectOpts } = opts;
	const turned = rotateImage(image, rotation);

	onStage?.('detecting');
	const boxes = await detectScaleNormalized(
		detector,
		turned.rgb,
		turned.width,
		turned.height,
		detectOpts
	);
	onStage?.('classifying');
	const bits = await classifier.classify(turned.rgb, turned.width, turned.height, boxes);

	return { rotation, cells: boxes.map((b, i) => ({ ...b, bits: bits[i] })) };
}
