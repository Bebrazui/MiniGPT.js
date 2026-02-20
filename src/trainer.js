export class Trainer {
  constructor({ model, ops, batchSize, epochs, lr, onEpoch, onLog }) {
    this.model = model;
    this.ops = ops;
    this.batchSize = batchSize;
    this.epochs = epochs;
    this.lr = lr;
    this.onEpoch = onEpoch || (() => {});
    this.onLog = onLog || (() => {});
    this.shouldStop = false;
  }

  stop() {
    this.shouldStop = true;
  }

  async train(dataset) {
    this.shouldStop = false;
    const dIn = dataset.inDim;
    const dOut = dataset.outDim;
    const nSamples = Math.floor(dataset.x.length / dIn);
    const nTargets = Math.floor(dataset.y.length / dOut);
    const n = Math.min(nSamples, nTargets);

    for (let epoch = 1; epoch <= this.epochs; epoch++) {
      if (this.shouldStop) break;
      let epochLoss = 0;
      let steps = 0;

      for (let i = 0; i < n; i += this.batchSize) {
        if (this.shouldStop) break;
        const end = Math.min(i + this.batchSize, n);
        const b = end - i;

        const xBatch = dataset.x.subarray(i * dIn, end * dIn);
        const yBatch = dataset.y.subarray(i * dOut, end * dOut);
        if (xBatch.length !== b * dIn || yBatch.length !== b * dOut) {
          continue;
        }

        const xGpu = this.ops.e.createFloatBuffer(xBatch);
        const yGpu = this.ops.e.createFloatBuffer(yBatch);

        const cache = this.model.forward(xGpu, b);
        const loss = await this.model.loss(cache.yhat, yGpu, b);
        this.model.backward(xGpu, yGpu, cache, b, this.lr);

        epochLoss += loss;
        steps += 1;
      }

      const avgLoss = steps > 0 ? epochLoss / steps : Number.NaN;
      this.onEpoch({ epoch, loss: avgLoss, lr: this.lr, steps });
      this.onLog(`epoch ${String(epoch).padStart(3)} | loss ${avgLoss.toFixed(6)} | lr ${this.lr.toFixed(5)}`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }
}
