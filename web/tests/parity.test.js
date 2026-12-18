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
