/**
 * Pure-JavaScript Float32 inference engine for quickdraw_gesture_cnn (220,903 params).
 * Runs 100% client-side in any modern browser or Node.js with zero external libraries.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.GestureWebCNN = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const SPELL_META = {
    meteor: { symbol: "triangle", spellEn: "Meteor Strike", spellVi: "Thiên Thạch" },
    wind: { symbol: "zigzag", spellEn: "Gale Storm", spellVi: "Bão Gió" },
    barrier: { symbol: "circle", spellEn: "Arcane Barrier", spellVi: "Kết Giới" },
  };

  function conv2dSameRelu(input, h, w, cIn, weight, bias, kh, kw, cOut) {
    const out = new Float32Array(h * w * cOut);
    const padH = (kh - 1) >> 1;
    const padW = (kw - 1) >> 1;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const outBase = (y * w + x) * cOut;
        for (let oc = 0; oc < cOut; oc++) {
          out[outBase + oc] = bias[oc];
        }
        for (let ky = 0; ky < kh; ky++) {
          const iy = y + ky - padH;
          if (iy < 0 || iy >= h) continue;
          for (let kx = 0; kx < kw; kx++) {
            const ix = x + kx - padW;
            if (ix < 0 || ix >= w) continue;
            const inBase = (iy * w + ix) * cIn;
            const wBase0 = (ky * kw + kx) * cIn * cOut;
            for (let ic = 0; ic < cIn; ic++) {
              const v = input[inBase + ic];
              if (v === 0) continue;
              const wBase = wBase0 + ic * cOut;
              for (let oc = 0; oc < cOut; oc++) {
                out[outBase + oc] += v * weight[wBase + oc];
              }
            }
          }
        }
        for (let oc = 0; oc < cOut; oc++) {
          if (out[outBase + oc] < 0) out[outBase + oc] = 0;
        }
      }
    }
    return out;
  }

  function maxPool2d2x2(input, h, w, c) {
    const oh = h >> 1;
    const ow = w >> 1;
    const out = new Float32Array(oh * ow * c);
    for (let y = 0; y < oh; y++) {
      const iy0 = y * 2;
      const iy1 = iy0 + 1;
      for (let x = 0; x < ow; x++) {
        const ix0 = x * 2;
        const ix1 = ix0 + 1;
        const p00 = (iy0 * w + ix0) * c;
        const p01 = (iy0 * w + ix1) * c;
        const p10 = (iy1 * w + ix0) * c;
        const p11 = (iy1 * w + ix1) * c;
        const oBase = (y * ow + x) * c;
        for (let ch = 0; ch < c; ch++) {
          let m = input[p00 + ch];
          const v01 = input[p01 + ch];
          const v10 = input[p10 + ch];
          const v11 = input[p11 + ch];
          if (v01 > m) m = v01;
          if (v10 > m) m = v10;
          if (v11 > m) m = v11;
          out[oBase + ch] = m;
        }
      }
    }
    return out;
  }

  function denseLayer(input, inDim, weight, bias, outDim, relu) {
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      out[o] = bias[o];
    }
    for (let i = 0; i < inDim; i++) {
      const v = input[i];
      if (v === 0) continue;
      const wBase = i * outDim;
      for (let o = 0; o < outDim; o++) {
        out[o] += v * weight[wBase + o];
      }
    }
    if (relu) {
      for (let o = 0; o < outDim; o++) {
        if (out[o] < 0) out[o] = 0;
      }
    }
    return out;
  }

  function softmax(logits) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      exps[i] = Math.exp(logits[i] - maxVal);
      sum += exps[i];
    }
    for (let i = 0; i < logits.length; i++) {
      exps[i] /= sum;
    }
    return exps;
  }

  function normalizedEntropy(probs) {
    let ent = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = Math.max(1e-12, Math.min(1, probs[i]));
      ent -= p * Math.log(p);
    }
    return ent / Math.log(probs.length);
  }

  function createEngine(manifest, arrayBuffer) {
    const weights = {};
    for (const t of manifest.tensors) {
      weights[t.name] = new Float32Array(arrayBuffer, t.offset * 4, t.length);
    }
    const labels = manifest.labels || ["meteor", "wind", "barrier"];
    const policy = manifest.policy || {
      confidenceThreshold: 0.55,
      maxNormalizedEntropy: 0.65,
      minTop2Margin: 0.20,
      minInkRatio: 0.015,
      maxInkRatio: 0.75,
    };

    function forward(input64x64) {
      let x = conv2dSameRelu(input64x64, 64, 64, 1, weights.conv1_w, weights.conv1_b, 5, 5, 24);
      x = maxPool2d2x2(x, 64, 64, 24);
      x = conv2dSameRelu(x, 32, 32, 24, weights.conv2_w, weights.conv2_b, 3, 3, 36);
      x = maxPool2d2x2(x, 32, 32, 36);
      x = conv2dSameRelu(x, 16, 16, 36, weights.conv3_w, weights.conv3_b, 3, 3, 48);
      x = maxPool2d2x2(x, 16, 16, 48);
      const hidden = denseLayer(x, 3072, weights.dense1_w, weights.dense1_b, 64, true);
      const logits = denseLayer(hidden, 64, weights.dense2_w, weights.dense2_b, 3, false);
      return softmax(logits);
    }

    function predict(input64x64) {
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const probs = forward(input64x64);
      const latencyMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;

      let inkCount = 0;
      for (let i = 0; i < input64x64.length; i++) {
        if (input64x64[i] > 0.12) inkCount++;
      }
      const inkRatio = inkCount / input64x64.length;

      let bestIdx = 0;
      let secondVal = -1;
      for (let i = 0; i < probs.length; i++) {
        if (probs[i] > probs[bestIdx]) {
          secondVal = probs[bestIdx];
          bestIdx = i;
        } else if (i !== bestIdx && probs[i] > secondVal) {
          secondVal = probs[i];
        }
      }
      if (bestIdx === 0) {
        secondVal = Math.max(probs[1], probs[2]);
      }

      const confidence = probs[bestIdx];
      const margin = confidence - secondVal;
      const entropy = normalizedEntropy(probs);
      const label = labels[bestIdx];
      const meta = SPELL_META[label];

      let rejectionReason = null;
      if (inkRatio < policy.minInkRatio) {
        rejectionReason = `Stroke too sparse (ink_ratio=${inkRatio.toFixed(3)}).`;
      } else if (inkRatio > policy.maxInkRatio) {
        rejectionReason = `Filled/scribbled canvas detected (ink_ratio=${inkRatio.toFixed(3)}).`;
      } else if (confidence < policy.confidenceThreshold) {
        rejectionReason = `Low confidence (${confidence.toFixed(2)} < ${policy.confidenceThreshold.toFixed(2)}).`;
      } else if (entropy > policy.maxNormalizedEntropy) {
        rejectionReason = `High entropy (${entropy.toFixed(2)} > ${policy.maxNormalizedEntropy.toFixed(2)}); ambiguous shape.`;
      } else if (margin < policy.minTop2Margin) {
        rejectionReason = `Ambiguous top-2 margin (${margin.toFixed(2)} < ${policy.minTop2Margin.toFixed(2)}).`;
      }

      const probMap = {};
      for (let i = 0; i < labels.length; i++) {
        probMap[labels[i]] = Number(probs[i].toFixed(4));
      }

      return {
        label,
        symbol: meta.symbol,
        spell_en: meta.spellEn,
        spell_vi: meta.spellVi,
        confidence: Number(confidence.toFixed(4)),
        accepted: rejectionReason === null,
        rejection_reason: rejectionReason,
        probabilities: probMap,
        normalized_entropy: Number(entropy.toFixed(4)),
        top2_margin: Number(margin.toFixed(4)),
        ink_ratio: Number(inkRatio.toFixed(4)),
        latency_ms: Number(latencyMs.toFixed(2)),
        model_version: manifest.version,
        runtime: "browser-float32-js",
      };
    }

    return { forward, predict };
  }

  return { createEngine };
});
