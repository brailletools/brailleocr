# @brailletools/brailleocr-web

Reads braille from a photo, in the browser. It finds braille cells with a small YOLOv8 model,
reads each cell's dots with a MobileNetV2 model, and lays the cells out in lines. Both models run
on the user's device through [onnxruntime-web](https://onnxruntime.ai/), so the photo never leaves
the browser.

This is the photo reader behind the [brailletools web editor](https://brailletools.org/).

## Install

```bash
npm install @brailletools/brailleocr-web onnxruntime-web
```

`onnxruntime-web` is a peer dependency: your app and this package must share one copy, so that
settings you make on `ort.env` (for example the WebAssembly thread count) apply to the models
this package loads.

## Models

The models are not in this package. Download `cell_detector.onnx` and `cell_classifier.onnx` from a
tagged release of [brailletools/dataset](https://github.com/brailletools/dataset) (under
`models/`) and serve them from your own site, e.g.

```
https://raw.githubusercontent.com/brailletools/dataset/v0.2.1/models/cell_detector.onnx
https://raw.githubusercontent.com/brailletools/dataset/v0.2.1/models/cell_classifier.onnx
```

The web editor fetches them at build time with
[`scripts/fetch-models.mjs`](https://github.com/brailletools/webeditor/blob/main/scripts/fetch-models.mjs).

## Usage

```js
import {
	CellDetector,
	CellClassifier,
	readPage,
	layoutCellsIntoLines,
	layoutToUnicodeBraille
} from '@brailletools/brailleocr-web';

const detector = await CellDetector.load('/models/cell_detector.onnx');
const classifier = await CellClassifier.load('/models/cell_classifier.onnx');

// image: { rgb, width, height }, where rgb is a Float32Array of 0-255 values,
// three per pixel (R, G, B), row by row: e.g. from canvas getImageData() minus alpha
const { cells } = await readPage(detector, classifier, image, {
	rotation: 0, // 0, 90, 180 or 270: turn the photo first
	side: 'front', // 'back' reads the raised dots from behind the page
	light: 'top' // 'bottom' if the light comes from the bottom of the photo
});

const text = layoutToUnicodeBraille(layoutCellsIntoLines(cells)); // Unicode braille, one line per row
```

To choose the execution backend (WebGPU or WebAssembly), create the sessions yourself with
`ort.InferenceSession.create(url, { executionProviders: [...] })` and pass them to
`new CellDetector(session)` and `new CellClassifier(session)`. The web editor's
[`src/lib/ocr/`](https://github.com/brailletools/webeditor/tree/main/src/lib/ocr) runs the whole
reader in a Web Worker and falls back from WebGPU to WebAssembly; it is a complete example.

Lower-level pieces (tiled detection, line layout, skew estimation, image operations) are also
exported; see [`src/index.js`](./src/index.js).

## License

BSD-3-Clause. See [LICENSE.md](https://github.com/brailletools/brailleocr/blob/main/LICENSE.md).
