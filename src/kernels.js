export const WGSL = {
  matmul: `
struct Dims {
  m: u32,
  n: u32,
  k: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  if (row >= dims.m || col >= dims.n) { return; }
  var acc = 0.0;
  for (var i: u32 = 0u; i < dims.k; i = i + 1u) {
    acc = acc + a[row * dims.k + i] * b[i * dims.n + col];
  }
  out[row * dims.n + col] = acc;
}
`,
  addBias: `
struct Dims {
  m: u32,
  n: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = dims.m * dims.n;
  if (idx >= total) { return; }
  let col = idx % dims.n;
  x[idx] = x[idx] + b[col];
}
`,
  relu: `
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&x)) { return; }
  if (x[i] < 0.0) { x[i] = 0.0; }
}
`,
  reluBackward: `
@group(0) @binding(0) var<storage, read> z: array<f32>;
@group(0) @binding(1) var<storage, read_write> dz: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&dz)) { return; }
  if (z[i] <= 0.0) { dz[i] = 0.0; }
}
`,
  mseGrad: `
struct Meta {
  n: u32,
  scale_num: u32,
  scale_den: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> y_true: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad: array<f32>;
@group(0) @binding(3) var<uniform> cfg: Meta;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cfg.n) { return; }
  let s = f32(cfg.scale_num) / f32(cfg.scale_den);
  grad[i] = s * (pred[i] - y_true[i]);
}
`,
  reduceMSE: `
struct Meta {
  n: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> y_true: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> cfg: Meta;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x > 0u) { return; }
  var acc = 0.0;
  for (var i: u32 = 0u; i < cfg.n; i = i + 1u) {
    let d = pred[i] - y_true[i];
    acc = acc + d * d;
  }
  out[0] = acc / f32(cfg.n);
}
`,
  transpose: `
struct Dims {
  m: u32,
  n: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  if (row >= dims.m || col >= dims.n) { return; }
  out[col * dims.m + row] = inp[row * dims.n + col];
}
`,
  sumRows: `
struct Dims {
  m: u32,
  n: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= dims.n) { return; }
  var acc = 0.0;
  for (var r: u32 = 0u; r < dims.m; r = r + 1u) {
    acc = acc + inp[r * dims.n + col];
  }
  out[col] = acc;
}
`,
  sgdUpdate: `
struct Meta {
  n: u32,
  lr_num: u32,
  lr_den: u32,
  _pad: u32,
}
@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<uniform> cfg: Meta;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cfg.n) { return; }
  let lr = f32(cfg.lr_num) / f32(cfg.lr_den);
  param[i] = param[i] - lr * grad[i];
}
`,
};
