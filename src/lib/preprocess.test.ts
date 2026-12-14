import assert from "node:assert/strict";
import test from "node:test";
import {
  findFundusBoundingBox,
  normalizeRgbaToNchw,
  softmax,
} from "./preprocess.ts";

test("findFundusBoundingBox crops black border around centered bright region", () => {
  const w = 20;
  const h = 20;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 5; y < 15; y++) {
    for (let x = 4; x < 16; x++) {
      const i = (y * w + x) * 4;
      rgba[i] = 180;
      rgba[i + 1] = 90;
      rgba[i + 2] = 40;
      rgba[i + 3] = 255;
    }
  }
  const box = findFundusBoundingBox(rgba, w, h, 10);
  assert.deepEqual(box, { x: 4, y: 5, w: 12, h: 10 });
});

test("findFundusBoundingBox falls back to full frame when foreground <10%", () => {
  const w = 20;
  const h = 20;
  const rgba = new Uint8ClampedArray(w * h * 4);
  rgba[0] = 255;
  rgba[1] = 255;
  rgba[2] = 255;
  rgba[3] = 255;
  const box = findFundusBoundingBox(rgba, w, h, 10);
  assert.deepEqual(box, { x: 0, y: 0, w, h });
});

test("normalizeRgbaToNchw outputs NCHW ImageNet-normalized floats", () => {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255]);
  const out = normalizeRgbaToNchw(rgba, 1);
  assert.equal(out.length, 3);
  assert.ok(Math.abs(out[0] - (1 - 0.485) / 0.229) < 1e-5);
  assert.ok(Math.abs(out[1] - (0 - 0.456) / 0.224) < 1e-5);
  assert.ok(Math.abs(out[2] - (0 - 0.406) / 0.225) < 1e-5);
});

test("softmax sums to 1 and preserves argmax", () => {
  const probs = softmax([1.0, 3.0, 2.0]);
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
  assert.ok(probs[1] > probs[2] && probs[2] > probs[0]);
});
