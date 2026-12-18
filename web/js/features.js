/**
 * Biomechanical 70-feature extractor — exact port of feature_extractor.py.
 */

export const JOINTS = [
  [0, 1, 2], [1, 2, 3], [2, 3, 4],         // Thumb
  [0, 5, 6], [5, 6, 7], [6, 7, 8],         // Index
  [0, 9, 10], [9, 10, 11], [10, 11, 12],   // Middle
  [0, 13, 14], [13, 14, 15], [14, 15, 16], // Ring
  [0, 17, 18], [17, 18, 19], [18, 19, 20], // Pinky
];

export const FINGERTIPS = [4, 8, 12, 16, 20];

/**
 * Extract 70 scale-invariant, aspect-normalized biomechanical features from 21 landmarks.
 * @param {Array<{x:number,y:number}|number[]>} landmarks
 * @param {number} frameW
 * @param {number} frameH
 * @param {boolean} mirror
 * @param {Float32Array} [out] Optional pre-allocated 70-element buffer
 * @returns {Float32Array}
 */
export function extractBiomechanicalFeatures(
  landmarks,
  frameW = 1,
  frameH = 1,
  mirror = false,
  out = null
) {
  const xs = new Float32Array(21);
  const ys = new Float32Array(21);
  for (let i = 0; i < 21; i++) {
    const lm = landmarks[i];
    const lx = Array.isArray(lm) ? lm[0] : lm.x;
    const ly = Array.isArray(lm) ? lm[1] : lm.y;
    xs[i] = (mirror ? -lx : lx) * frameW;
    ys[i] = ly * frameH;
  }

  const p0x = xs[0];
  const p0y = ys[0];
  const p9x = xs[9];
  const p9y = ys[9];

  let palmLen = Math.hypot(p9x - p0x, p9y - p0y);
  if (palmLen < 1e-4) {
    palmLen = 1.0;
  }

  const features = out instanceof Float32Array && out.length === 70 ? out : new Float32Array(70);
  let idx = 0;

  // 1. 40 Palm-normalized coordinates relative to wrist
  for (let i = 1; i < 21; i++) {
    features[idx++] = (xs[i] - p0x) / palmLen;
    features[idx++] = (ys[i] - p0y) / palmLen;
  }

  // 2. 15 Joint Flexion Angles
  for (let j = 0; j < JOINTS.length; j++) {
    const [a, b, c] = JOINTS[j];
    const bax = Math.fround(xs[a] - xs[b]);
    const bay = Math.fround(ys[a] - ys[b]);
    const bcx = Math.fround(xs[c] - xs[b]);
    const bcy = Math.fround(ys[c] - ys[b]);
    const normBa = Math.fround(Math.hypot(bax, bay));
    const normBc = Math.fround(Math.hypot(bcx, bcy));
    let angle = 0.0;
    if (normBa > 1e-5 && normBc > 1e-5) {
      let cosAng = Math.fround(Math.fround(Math.fround(bax * bcx) + Math.fround(bay * bcy)) / Math.fround(normBa * normBc));
      if (cosAng > 1.0) cosAng = 1.0;
      if (cosAng < -1.0) cosAng = -1.0;
      angle = Math.acos(cosAng);
    }
    features[idx++] = angle;
  }

  // 3. 10 Pairwise Fingertip Distances
  for (let i = 0; i < FINGERTIPS.length; i++) {
    const ti = FINGERTIPS[i];
    for (let j = i + 1; j < FINGERTIPS.length; j++) {
      const tj = FINGERTIPS[j];
      features[idx++] = Math.hypot(xs[ti] - xs[tj], ys[ti] - ys[tj]) / palmLen;
    }
  }

  // 4. 5 Fingertip-to-Wrist Distances
  for (let i = 0; i < FINGERTIPS.length; i++) {
    const t = FINGERTIPS[i];
    features[idx++] = Math.hypot(xs[t] - p0x, ys[t] - p0y) / palmLen;
  }

  return features;
}
