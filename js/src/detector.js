import * as ort from 'onnxruntime-web';
import { letterbox, hwcToChwNormalized } from './imageOps.js';
import { nms } from './nms.js';

// Two detections overlapping more than this (intersection over union) are one cell. Cells
// don't overlap on a single-sided page, so this is far below the usual object-detection 0.7,
// which let a full box and a partial one survive on the same cell. It must not go too low:
// on two-sided pages the front and back cells do overlap, and at 0.1 the reader lost over a
// quarter of the labeled cells on DSBI development pages (AUDIT G5). reader.py uses the same
// value.
export const NMS_IOU = 0.3;

// Most cells one detector call may return. A tile of the first pass can hold far more than
// the usual object-detection limit of 300 when cells are small, and anything over the limit
// is dropped without notice, which also skews the cell size the second pass is tiled from.
// reader.py uses the same value.
export const MAX_DET = 2000;

/**
 * Wraps the exported cell_detector.onnx (YOLOv8, single "cell" class,
 * exported with dynamic=True — see brailleocr/export_onnx.py for why that's
 * required for parity with the .pt model, not just a size optimization).
 */
export class CellDetector {
	constructor(session) {
		this.session = session;
	}

	static async load(modelUrl) {
		const session = await ort.InferenceSession.create(modelUrl);
		return new CellDetector(session);
	}

	/**
	 * @param {Float32Array} rgbHwc - HWC RGB pixel data, values 0-255
	 * @param {number} srcW
	 * @param {number} srcH
	 * @param {{confThreshold?: number, iouThreshold?: number, maxDet?: number}} [opts]
	 * @returns {Array<{cx: number, cy: number, w: number, h: number, conf: number}>}
	 *   Boxes in original-image pixel coordinates.
	 */
	async detect(rgbHwc, srcW, srcH, opts = {}) {
		const { confThreshold = 0.05, iouThreshold = NMS_IOU, maxDet = MAX_DET } = opts;

		const lb = letterbox(rgbHwc, srcW, srcH, 640, 640);
		const chw = hwcToChwNormalized(lb.data, lb.w, lb.h);

		const input = new ort.Tensor('float32', chw, [1, 3, lb.h, lb.w]);
		const outputs = await this.session.run({ [this.session.inputNames[0]]: input });
		const raw = outputs[this.session.outputNames[0]];

		// Validate the layout BEFORE indexing into raw.data below -- the loop
		// assumes exactly 5 attribute rows (cx,cy,w,h,conf), and reading it
		// against a differently-shaped output would silently produce garbage
		// (or read out of bounds) rather than fail loudly.
		if (raw.dims.length !== 3 || raw.dims[1] !== 5) {
			throw new Error(`Unexpected detector output shape: (${raw.dims.join(', ')})`);
		}
		const [, , numAnchors] = raw.dims;
		const data = raw.data;

		// Raw layout: (1, 5, numAnchors) — row 0-3 = cx,cy,w,h (already decoded
		// to letterboxed-image pixel space by the export), row 4 = confidence
		// (sigmoid already applied). See scoping notes: this is the standard
		// ultralytics ONNX export layout for a single-class detector.
		const candidates = [];
		for (let i = 0; i < numAnchors; i++) {
			const conf = data[4 * numAnchors + i];
			if (conf < confThreshold) continue;
			candidates.push({
				cx: data[0 * numAnchors + i],
				cy: data[1 * numAnchors + i],
				w: data[2 * numAnchors + i],
				h: data[3 * numAnchors + i],
				conf
			});
		}

		const kept = nms(candidates, iouThreshold, maxDet);

		// Map from letterboxed 640-space back to original image coordinates.
		return kept.map((b) => ({
			cx: (b.cx - lb.padLeft) / lb.scale,
			cy: (b.cy - lb.padTop) / lb.scale,
			w: b.w / lb.scale,
			h: b.h / lb.scale,
			conf: b.conf
		}));
	}
}
