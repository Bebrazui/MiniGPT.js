import { WGSL } from './kernels.js';

function ceilDiv(x, y) { return Math.ceil(x / y); }

export class Ops {
  constructor(engine) {
    this.e = engine;
    this.device = engine.device;
    this.p = {
      matmul: engine.createPipeline('matmul', WGSL.matmul),
      addBias: engine.createPipeline('addBias', WGSL.addBias),
      relu: engine.createPipeline('relu', WGSL.relu),
      reluBackward: engine.createPipeline('reluBackward', WGSL.reluBackward),
      mseGrad: engine.createPipeline('mseGrad', WGSL.mseGrad),
      reduceMSE: engine.createPipeline('reduceMSE', WGSL.reduceMSE),
      transpose: engine.createPipeline('transpose', WGSL.transpose),
      sumRows: engine.createPipeline('sumRows', WGSL.sumRows),
      sgdUpdate: engine.createPipeline('sgdUpdate', WGSL.sgdUpdate),
    };
  }

  zeros(n) {
    return this.e.createFloatBuffer(new Float32Array(n));
  }

  random(n, scale = 0.05) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (Math.random() * 2 - 1) * scale;
    return this.e.createFloatBuffer(out);
  }

  matmul(a, b, m, n, k) {
    const out = this.zeros(m * n);
    const dims = this.e.createUniformU32([m, n, k, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.matmul.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: a } },
        { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: out } },
        { binding: 3, resource: { buffer: dims } },
      ],
    });
    this.e.dispatch(this.p.matmul, bind, ceilDiv(n, 8), ceilDiv(m, 8), 1);
    return out;
  }

  addBias(x, b, m, n) {
    const dims = this.e.createUniformU32([m, n, 0, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.addBias.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: x } },
        { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    this.e.dispatch(this.p.addBias, bind, ceilDiv(m * n, 64), 1, 1);
  }

  reluInPlace(x, n) {
    const bind = this.device.createBindGroup({
      layout: this.p.relu.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: x } }],
    });
    this.e.dispatch(this.p.relu, bind, ceilDiv(n, 64), 1, 1);
  }

  reluBackwardInPlace(z, dz, n) {
    const bind = this.device.createBindGroup({
      layout: this.p.reluBackward.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: z } },
        { binding: 1, resource: { buffer: dz } },
      ],
    });
    this.e.dispatch(this.p.reluBackward, bind, ceilDiv(n, 64), 1, 1);
  }

  transpose(x, m, n) {
    const out = this.zeros(n * m);
    const dims = this.e.createUniformU32([m, n, 0, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.transpose.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: x } },
        { binding: 1, resource: { buffer: out } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    this.e.dispatch(this.p.transpose, bind, ceilDiv(n, 8), ceilDiv(m, 8), 1);
    return out;
  }

  sumRows(x, m, n) {
    const out = this.zeros(n);
    const dims = this.e.createUniformU32([m, n, 0, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.sumRows.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: x } },
        { binding: 1, resource: { buffer: out } },
        { binding: 2, resource: { buffer: dims } },
      ],
    });
    this.e.dispatch(this.p.sumRows, bind, ceilDiv(n, 64), 1, 1);
    return out;
  }

  mseGrad(pred, target, n) {
    const grad = this.zeros(n);
    const meta = this.e.createUniformU32([n, 2, n, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.mseGrad.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: pred } },
        { binding: 1, resource: { buffer: target } },
        { binding: 2, resource: { buffer: grad } },
        { binding: 3, resource: { buffer: meta } },
      ],
    });
    this.e.dispatch(this.p.mseGrad, bind, ceilDiv(n, 64), 1, 1);
    return grad;
  }

  reduceMSE(pred, target, n) {
    const out = this.zeros(1);
    const meta = this.e.createUniformU32([n, 0, 0, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.reduceMSE.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: pred } },
        { binding: 1, resource: { buffer: target } },
        { binding: 2, resource: { buffer: out } },
        { binding: 3, resource: { buffer: meta } },
      ],
    });
    this.e.dispatch(this.p.reduceMSE, bind, 1, 1, 1);
    return out;
  }

  sgdUpdate(param, grad, n, lr) {
    const denom = 1_000_000;
    const num = Math.max(0, Math.floor(lr * denom));
    const meta = this.e.createUniformU32([n, num, denom, 0]);
    const bind = this.device.createBindGroup({
      layout: this.p.sgdUpdate.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: param } },
        { binding: 1, resource: { buffer: grad } },
        { binding: 2, resource: { buffer: meta } },
      ],
    });
    this.e.dispatch(this.p.sgdUpdate, bind, ceilDiv(n, 64), 1, 1);
  }
}
