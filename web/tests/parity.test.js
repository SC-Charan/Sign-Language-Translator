import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { extractBiomechanicalFeatures } from "../js/features.js";
import { SignClassifier } from "../js/classifier.js";
import { Debouncer } from "../js/debouncer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..", "..");
const fixtures = JSON.parse(fs.readFileSync(path.join(rootDir, "tests", "fixtures", "parity.json"), "utf8"));
const modelSpec = JSON.parse(fs.readFileSync(path.join(rootDir, "web", "model", "model.json"), "utf8"));

test("JS feature extractor and classifier match Python model_v2 on 55 fixtures", () => {
  const clf = new SignClassifier(modelSpec);
  const buf = new Float32Array(70);
  let maxFeatureDiff = 0;
  let maxProbDiff = 0;

  for (const c of fixtures.feature_cases) {
    const feats = extractBiomechanicalFeatures(c.landmarks, c.frame_w, c.frame_h, c.mirror, buf);
    assert.equal(feats.length, 70);

    for (let i = 0; i < 70; i++) {
      const diff = Math.abs(feats[i] - c.features[i]);
      if (diff > maxFeatureDiff) maxFeatureDiff = diff;
      assert.ok(diff < 1e-4, `Case ${c.id} feature[${i}] diff=${diff}`);
    }

    const pred = clf.predict(feats);
    assert.equal(pred.char, c.predicted_class, `Case ${c.id} class mismatch`);
    for (let i = 0; i < pred.probs.length; i++) {
      const pDiff = Math.abs(pred.probs[i] - c.probabilities[i]);
      if (pDiff > maxProbDiff) maxProbDiff = pDiff;
      assert.ok(pDiff < 1e-4, `Case ${c.id} prob[${i}] diff=${pDiff}`);
    }
  }

  console.log(`Parity verified (${fixtures.feature_cases.length} cases): maxFeatureDiff=${maxFeatureDiff.toExponential(2)}, maxProbDiff=${maxProbDiff.toExponential(2)}`);
});

test("JS Debouncer matches Python Debouncer on scripted sequence", () => {
  let fakeNow = 100.0;
  const deb = new Debouncer(9, 5, () => fakeNow);

  for (let i = 0; i < fixtures.debouncer_cases.length; i++) {
    const step = fixtures.debouncer_cases[i];
    fakeNow = step.timestamp;
    const res = deb.update(
      step.input.char,
      step.input.conf,
      step.input.hand_present,
      step.input.req_frames,
      step.input.min_conf,
      step.input.repeat_cooldown
    );
    assert.equal(res.displayChar, step.expected.display_char, `step ${i} displayChar`);
    assert.ok(Math.abs(res.progress - step.expected.progress) < 1e-6, `step ${i} progress`);
    assert.equal(res.committedChar, step.expected.committed_char, `step ${i} committedChar`);
    assert.equal(res.note, step.expected.note, `step ${i} note`);
  }
});

test("JS app passes videoWidth/videoHeight and measures aspect-ratio feature diffs vs 1:1", () => {
  const appSrc = fs.readFileSync(path.join(rootDir, "web", "js", "app.js"), "utf8");
  assert.match(appSrc, /extractBiomechanicalFeatures\(lm,\s*w,\s*h,\s*false,\s*featureBuf\)/);

  const lms = fixtures.feature_cases[0].landmarks;
  const f11 = extractBiomechanicalFeatures(lms, 1, 1, false);
  for (const [label, fw, fh] of [["640x480", 640, 480], ["1280x720", 1280, 720], ["720x1280", 720, 1280]]) {
    const fr = extractBiomechanicalFeatures(lms, fw, fh, false);
    let maxDiff = 0;
    let sumAbs = 0;
    for (let i = 0; i < 70; i++) {
      const d = Math.abs(fr[i] - f11[i]);
      if (d > maxDiff) maxDiff = d;
      sumAbs += d;
    }
    console.log(`Aspect ${label} vs 1:1 -> meanAbsDiff=${(sumAbs / 70).toFixed(4)}, maxDiff=${maxDiff.toFixed(4)}`);
    assert.ok(maxDiff > 0, `Expected non-zero aspect difference for ${label}`);
  }
});
