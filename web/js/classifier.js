/**
 * Plain-JS MLP / Logistic classifier for exported biomechanical_mlp_json_v1 models.
 */

export class SignClassifier {
  /**
   * @param {object} spec Parsed model/model.json payload
   */
  constructor(spec) {
    if (!spec || spec.format !== "biomechanical_mlp_json_v1") {
      throw new Error("Unsupported model JSON format");
    }
    this.spec = spec;
    this.classes = spec.classes;
    this.featureDim = spec.feature_dim;
    this.mean = Float64Array.from(spec.scaler.mean);
    this.scale = Float64Array.from(spec.scaler.scale);
    this.layers = spec.layers.map((l) => ({
      inDim: l.weights.length,
      outDim: l.bias.length,
      weights: l.weights.map((row) => Float64Array.from(row)),
      bias: Float64Array.from(l.bias),
      activation: l.activation,
    }));
  }

  /**
   * Run forward pass on a 70-element feature vector.
   * @param {ArrayLike<number>} features
   * @returns {{ char: string, conf: number, top3: Array<[string, number]>, probs: number[] }}
   */
  predict(features) {
    let h = new Float64Array(this.featureDim);
    for (let i = 0; i < this.featureDim; i++) {
      h[i] = (features[i] - this.mean[i]) / this.scale[i];
    }

    for (const layer of this.layers) {
      const next = new Float64Array(layer.outDim);
      for (let j = 0; j < layer.outDim; j++) {
        next[j] = layer.bias[j];
      }
      for (let i = 0; i < layer.inDim; i++) {
        const hi = h[i];
        if (hi === 0) continue;
        const row = layer.weights[i];
        for (let j = 0; j < layer.outDim; j++) {
          next[j] += hi * row[j];
        }
      }
      if (layer.activation === "relu") {
        for (let j = 0; j < layer.outDim; j++) {
          if (next[j] < 0) next[j] = 0;
        }
      } else if (layer.activation === "softmax") {
        let maxVal = -Infinity;
        for (let j = 0; j < layer.outDim; j++) {
          if (next[j] > maxVal) maxVal = next[j];
        }
        let sum = 0;
        for (let j = 0; j < layer.outDim; j++) {
          next[j] = Math.exp(next[j] - maxVal);
          sum += next[j];
        }
        for (let j = 0; j < layer.outDim; j++) {
          next[j] /= sum;
        }
      }
      h = next;
    }

    const probs = Array.from(h);
    const idxs = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const top3 = idxs.slice(0, 3).map((i) => [this.classes[i], probs[i]]);
    return {
      char: this.classes[idxs[0]],
      conf: probs[idxs[0]],
      top3,
      probs,
    };
  }
}

export async function loadClassifier(url = "./model/model.json") {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load model (${res.status} ${res.statusText})`);
  }
  const spec = await res.json();
  return new SignClassifier(spec);
}
