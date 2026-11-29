import { test } from 'node:test';
import assert from 'node:assert/strict';

import { readPage, rotateImage } from '../src/orientation.js';

/** 3x2 image whose red channel numbers the pixels 0..5, row by row. */
const numbered = () => {
	const rgb = new Float32Array(18);
	for (let i = 0; i < 6; i++) rgb[i * 3] = i;
	return { rgb, width: 3, height: 2 };
};
const reds = ({ rgb }) => Array.from({ length: rgb.length / 3 }, (_, i) => rgb[i * 3]);

test('rotateImage turns clockwise', () => {
	assert.deepEqual(reds(rotateImage(numbered(), 90)), [3, 0, 4, 1, 5, 2]);
	assert.deepEqual(reds(rotateImage(numbered(), 180)), [5, 4, 3, 2, 1, 0]);
	assert.deepEqual(reds(rotateImage(numbered(), 270)), [2, 5, 1, 4, 0, 3]);
	assert.equal(rotateImage(numbered(), 90).width, 2);
	assert.throws(() => rotateImage(numbered(), 45), /rotation/);
});

/** A page as long as the detector's tile, so it is passed to the detector unscaled. */
const page640 = () => {
	const image = { rgb: new Float32Array(640 * 320 * 3), width: 640, height: 320 };
	image.rgb[319 * 640 * 3] = 7; // the bottom-left pixel, which a clockwise turn puts top left
	return image;
};

/** Fakes standing in for the ONNX models, recording what they were shown. */
function fakes() {
	const seen = [];
	const detector = {
		async detect(rgb, w, h) {
			seen.push([w, h, rgb[0]]);
			return [{ cx: 1, cy: 1, w: 30, h: 46, conf: 0.9 }];
		}
	};
	const classifier = { classify: async (rgb, w, h, boxes) => boxes.map(() => '100000') };
	return { detector, classifier, seen };
}

test('readPage reads a photo as taken, in one pass, unless told to turn it', async () => {
	const { detector, classifier, seen } = fakes();
	const stages = [];
	const page = await readPage(detector, classifier, page640(), {
		onStage: (s) => stages.push(s)
	});
	assert.equal(page.rotation, 0);
	assert.deepEqual(seen, [[640, 320, 0]]);
	assert.deepEqual(stages, ['detecting', 'classifying']);
	assert.equal(page.cells[0].bits, '100000');
});

test('readPage applies the turn it is given', async () => {
	const { detector, classifier, seen } = fakes();
	const page = await readPage(detector, classifier, page640(), { rotation: 90 });
	assert.equal(page.rotation, 90);
	assert.deepEqual(seen, [[320, 640, 7]]);
});

test('readPage rejects a turn it cannot make, including the retired "auto"', async () => {
	const { detector, classifier } = fakes();
	await assert.rejects(
		() => readPage(detector, classifier, numbered(), { rotation: 'auto' }),
		/rotation/
	);
});
