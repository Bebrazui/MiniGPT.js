export class GpuEngine {
  constructor(device, adapterInfo = null) {
    this.device = device;
    this.adapterInfo = adapterInfo;
    this.cache = new Map();
  }

  static async create() {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error('GPU adapter was not found.');
    }
    const device = await adapter.requestDevice();

    let adapterInfo = null;
    try {
      if (typeof adapter.requestAdapterInfo === 'function') {
        adapterInfo = await adapter.requestAdapterInfo();
      } else if (adapter.info) {
        adapterInfo = adapter.info;
      }
    } catch (_) {
      adapterInfo = null;
    }

    device.addEventListener('uncapturederror', (event) => {
      // Surface validation/runtime issues from shaders and pipeline usage.
      console.error('WebGPU uncaptured error:', event.error?.message || event.error);
    });
    return new GpuEngine(device, adapterInfo);
  }

  createBuffer(byteLength, usage, mapped = false) {
    return this.device.createBuffer({ size: byteLength, usage, mappedAtCreation: mapped });
  }

  createFloatBuffer(data, usageExtra = 0) {
    const array = data instanceof Float32Array ? data : new Float32Array(data);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usageExtra;
    const buffer = this.createBuffer(array.byteLength, usage, true);
    new Float32Array(buffer.getMappedRange()).set(array);
    buffer.unmap();
    return buffer;
  }

  createUniformU32(values) {
    const bytes = Math.max(16, values.length * 4);
    const padded = new Uint32Array(bytes / 4);
    padded.set(values);
    const buffer = this.createBuffer(bytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, true);
    new Uint32Array(buffer.getMappedRange()).set(padded);
    buffer.unmap();
    return buffer;
  }

  async readFloatBuffer(buffer, length) {
    const readBuffer = this.createBuffer(length * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readBuffer, 0, length * 4);
    this.device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(readBuffer.getMappedRange()).slice();
    readBuffer.unmap();
    readBuffer.destroy();
    return out;
  }

  createPipeline(label, code, entryPoint = 'main') {
    const key = `${label}:${entryPoint}`;
    if (this.cache.has(key)) return this.cache.get(key);
    const module = this.device.createShaderModule({ code });
    const pipeline = this.device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint, constants: {} },
      label,
    });
    this.cache.set(key, pipeline);
    return pipeline;
  }

  dispatch(pipeline, bindGroup, x, y = 1, z = 1) {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(x, y, z);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
