export class MLP2 {
  constructor(ops, config) {
    this.ops = ops;
    this.inDim = config.inDim;
    this.hiddenDim = config.hiddenDim;
    this.outDim = config.outDim;

    this.W1 = ops.random(this.inDim * this.hiddenDim, 0.09);
    this.b1 = ops.random(this.hiddenDim, 0.01);
    this.W2 = ops.random(this.hiddenDim * this.outDim, 0.09);
    this.b2 = ops.random(this.outDim, 0.01);
  }

  paramCount() {
    return (
      this.inDim * this.hiddenDim +
      this.hiddenDim +
      this.hiddenDim * this.outDim +
      this.outDim
    );
  }

  forward(x, batch) {
    const z1 = this.ops.matmul(x, this.W1, batch, this.hiddenDim, this.inDim);
    this.ops.addBias(z1, this.b1, batch, this.hiddenDim);

    const a1 = this.ops.zeros(batch * this.hiddenDim);
    const dev = this.ops.device;
    {
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(z1, 0, a1, 0, batch * this.hiddenDim * 4);
      dev.queue.submit([enc.finish()]);
    }
    this.ops.reluInPlace(a1, batch * this.hiddenDim);

    const yhat = this.ops.matmul(a1, this.W2, batch, this.outDim, this.hiddenDim);
    this.ops.addBias(yhat, this.b2, batch, this.outDim);

    return { z1, a1, yhat };
  }

  backward(x, y, cache, batch, lr) {
    const { z1, a1, yhat } = cache;

    const dy = this.ops.mseGrad(yhat, y, batch * this.outDim);

    const a1T = this.ops.transpose(a1, batch, this.hiddenDim);
    const dW2 = this.ops.matmul(a1T, dy, this.hiddenDim, this.outDim, batch);
    const db2 = this.ops.sumRows(dy, batch, this.outDim);

    const w2T = this.ops.transpose(this.W2, this.hiddenDim, this.outDim);
    const dA1 = this.ops.matmul(dy, w2T, batch, this.hiddenDim, this.outDim);
    this.ops.reluBackwardInPlace(z1, dA1, batch * this.hiddenDim);

    const xT = this.ops.transpose(x, batch, this.inDim);
    const dW1 = this.ops.matmul(xT, dA1, this.inDim, this.hiddenDim, batch);
    const db1 = this.ops.sumRows(dA1, batch, this.hiddenDim);

    // dy already includes mean scaling from MSE, so no extra /batch here.
    this.ops.sgdUpdate(this.W2, dW2, this.hiddenDim * this.outDim, lr);
    this.ops.sgdUpdate(this.b2, db2, this.outDim, lr);
    this.ops.sgdUpdate(this.W1, dW1, this.inDim * this.hiddenDim, lr);
    this.ops.sgdUpdate(this.b1, db1, this.hiddenDim, lr);
  }

  async loss(yhat, y, batch) {
    const n = batch * this.outDim;
    const lossBuf = this.ops.reduceMSE(yhat, y, n);
    const gpuVal = await this.ops.e.readFloatBuffer(lossBuf, 1);

    // Diagnostic/ground-truth loss on CPU to avoid silent-zero logs when
    // a reduction kernel is invalid on some drivers.
    const pred = await this.ops.e.readFloatBuffer(yhat, n);
    const target = await this.ops.e.readFloatBuffer(y, n);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const d = pred[i] - target[i];
      acc += d * d;
    }
    const cpuLoss = acc / n;

    if (!Number.isFinite(gpuVal[0]) || Math.abs(gpuVal[0] - cpuLoss) > 1e-3) {
      console.warn('MSE mismatch (gpu vs cpu):', gpuVal[0], cpuLoss);
    }
    return cpuLoss;
  }

  async predictCpuArray(xFlat, inDim, batchSize = 256) {
    const nSamples = Math.floor(xFlat.length / inDim);
    const out = new Float32Array(nSamples * this.outDim);

    for (let i = 0; i < nSamples; i += batchSize) {
      const end = Math.min(i + batchSize, nSamples);
      const b = end - i;
      const xBatch = xFlat.subarray(i * inDim, end * inDim);
      const xGpu = this.ops.e.createFloatBuffer(xBatch);
      const cache = this.forward(xGpu, b);
      const pred = await this.ops.e.readFloatBuffer(cache.yhat, b * this.outDim);
      out.set(pred, i * this.outDim);
    }
    return out;
  }

  async exportWeights() {
    const W1 = await this.ops.e.readFloatBuffer(this.W1, this.inDim * this.hiddenDim);
    const b1 = await this.ops.e.readFloatBuffer(this.b1, this.hiddenDim);
    const W2 = await this.ops.e.readFloatBuffer(this.W2, this.hiddenDim * this.outDim);
    const b2 = await this.ops.e.readFloatBuffer(this.b2, this.outDim);
    return {
      type: 'MLP2',
      config: { inDim: this.inDim, hiddenDim: this.hiddenDim, outDim: this.outDim },
      weights: {
        W1: Array.from(W1),
        b1: Array.from(b1),
        W2: Array.from(W2),
        b2: Array.from(b2),
      },
      exportedAt: new Date().toISOString(),
    };
  }
}
