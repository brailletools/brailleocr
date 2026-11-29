// Reads one side of a page, at the turn the caller asks for.
//
// The detector and classifier were only trained on upright pages, so a sideways or
// upside-down photo reads as nonsense. Which way up a photo is, is left to the user: the
// automatic search this module used to hold turned pages the wrong way (it chose the
// direction from how often each dot row is used, which did not carry over to retrained
// models) and read most photos several times to do it.
//
// Light and side are left to the user for the same reason. The detector tells raised dots
// from the dents of the other side by their shadows, and learned them lit from the top of
// the page. Light from the bottom swaps the two; inverting the image roughly swaps them
// back. The other side of a double-sided page is the mirror image with the opposite
// shading: its dots are the dents seen from this side. Choosing between the two shadings by
// detection confidence was tried and dropped: it turned good pages into the other side.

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
 * Mirrors an image left to right.
 * @param {{rgb: Float32Array, width: number, height: number}} image - HWC RGB
 */
export function mirrorImage({ rgb, width, height }) {
	const out = new Float32Array(rgb.length);
	for (let y = 0; y < height; y++) {
		for (let x = 0; x < width; x++) {
			const src = (y * width + x) * 3;
			const dst = (y * width + width - 1 - x) * 3;
			out[dst] = rgb[src];
			out[dst + 1] = rgb[src + 1];
			out[dst + 2] = rgb[src + 2];
		}
	}
	return { rgb: out, width, height };
}

/**
 * Swaps light and dark.
 * @param {{rgb: Float32Array, width: number, height: number}} image - HWC RGB, 0-255
 */
export function invertImage({ rgb, width, height }) {
	return { rgb: rgb.map((v) => 255 - v), width, height };
}

/**
 * Turns the image as asked, then detects and classifies the cells of one side.
 *
 * @param {import('./detector.js').CellDetector} detector
 * @param {import('./classifier.js').CellClassifier} classifier
 * @param {{rgb: Float32Array, width: number, height: number}} image
 * @param {{rotation?: 0|90|180|270, side?: 'front'|'back', light?: 'top'|'bottom',
 *          confThreshold?: number, targetCellPx?: number,
 *          onStage?: (stage: 'detecting'|'classifying') => void}} [opts] - rotation is the
 *   clockwise turn to apply first (default 0: read the photo as taken). side is which side
 *   of the page to read (default 'front', the side facing the camera). light is the end of
 *   the turned page the light comes from (default 'top').
 * @returns {Promise<{rotation: 0|90|180|270, side: 'front'|'back', light: 'top'|'bottom',
 *          cells: Array<{cx:number, cy:number, w:number, h:number, conf:number, bits:string}>}>}
 *   Cell coordinates are in the turned image, mirrored left to right for the back side.
 */
export async function readPage(detector, classifier, image, opts = {}) {
	const { rotation = 0, side = 'front', light = 'top', onStage, ...detectOpts } = opts;
	if (!['front', 'back'].includes(side)) {
		throw new Error(`side must be 'front' or 'back', not ${side}`);
	}
	if (!['top', 'bottom'].includes(light)) {
		throw new Error(`light must be 'top' or 'bottom', not ${light}`);
	}
	let view = rotateImage(image, rotation);
	if (side === 'back') view = mirrorImage(view);
	if ((light === 'bottom') !== (side === 'back')) view = invertImage(view);

	onStage?.('detecting');
	const boxes = await detectScaleNormalized(
		detector,
		view.rgb,
		view.width,
		view.height,
		detectOpts
	);
	onStage?.('classifying');
	const bits = await classifier.classify(view.rgb, view.width, view.height, boxes);

	return { rotation, side, light, cells: boxes.map((b, i) => ({ ...b, bits: bits[i] })) };
}
