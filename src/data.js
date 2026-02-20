function makeRng(seed = 12345) {
  let state = seed >>> 0;
  return function rand() {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function sampleCore(rand, samples, inDim, outDim, noise = 0.03) {
  const x = new Float32Array(samples * inDim);
  const y = new Float32Array(samples * outDim);

  const trueW = [0.8, -1.2, 0.35, 1.7, -0.5, 1.1].slice(0, inDim);
  const trueB = 0.25;

  for (let i = 0; i < samples; i++) {
    let target = trueB;
    for (let j = 0; j < inDim; j++) {
      const v = (rand() * 2 - 1) * 2;
      x[i * inDim + j] = v;
      target += v * trueW[j];
    }
    target += (rand() * 2 - 1) * noise;
    y[i * outDim] = target;
  }

  return { x, y, inDim, outDim };
}

export function makeRegressionSplits({
  trainSamples = 4096,
  valSamples = 1024,
  inDim = 4,
  outDim = 1,
  noise = 0.03,
  seed = 42,
} = {}) {
  const trainRand = makeRng(seed);
  const valRand = makeRng(seed + 1);
  return {
    train: sampleCore(trainRand, trainSamples, inDim, outDim, noise),
    val: sampleCore(valRand, valSamples, inDim, outDim, noise),
    spec: {
      formula: 'y = b + sum(x_j * w_j) + noise',
      inDim,
      outDim,
      noise,
      seed,
      trainSamples,
      valSamples,
    },
  };
}
