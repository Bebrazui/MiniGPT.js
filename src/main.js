import { GpuEngine } from './engine.js';
import { Ops } from './ops.js';
import { MLP2 } from './model.js';
import { Trainer } from './trainer.js';
import { makeRegressionSplits } from './data.js';

const $ = (id) => document.getElementById(id);
const ui = {
  trainSamples: $('trainSamples'),
  valSamples: $('valSamples'),
  inDim: $('inDim'),
  hiddenDim: $('hiddenDim'),
  batchSize: $('batchSize'),
  epochs: $('epochs'),
  lr: $('lr'),
  noise: $('noise'),
  startBtn: $('startBtn'),
  stopBtn: $('stopBtn'),
  testBtn: $('testBtn'),
  downloadBtn: $('downloadBtn'),
  clearBtn: $('clearBtn'),
  status: $('status'),
  log: $('log'),
  meta: $('meta'),
  mTrainLoss: $('mTrainLoss'),
  mValMse: $('mValMse'),
  mValMae: $('mValMae'),
};

const state = {
  engine: null,
  ops: null,
  model: null,
  trainer: null,
  data: null,
  lastTrainLoss: null,
  lastVal: null,
};

function log(line, cls = '') {
  const span = cls ? `<span class="${cls}">${line}</span>` : line;
  ui.log.innerHTML += `${span}\n`;
  ui.log.scrollTop = ui.log.scrollHeight;
}

function getCfg() {
  return {
    trainSamples: Number(ui.trainSamples.value),
    valSamples: Number(ui.valSamples.value),
    inDim: Number(ui.inDim.value),
    hiddenDim: Number(ui.hiddenDim.value),
    batchSize: Number(ui.batchSize.value),
    epochs: Number(ui.epochs.value),
    lr: Number(ui.lr.value),
    noise: Number(ui.noise.value),
  };
}

function setRunning(running) {
  ui.startBtn.disabled = running;
  ui.stopBtn.disabled = !running;
  ui.testBtn.disabled = running || !state.model;
  ui.downloadBtn.disabled = running || !state.model;
}

function fmt(n, d = 6) {
  if (!Number.isFinite(n)) return '-';
  return n.toFixed(d);
}

function updateMetrics() {
  ui.mTrainLoss.textContent = fmt(state.lastTrainLoss, 6);
  ui.mValMse.textContent = fmt(state.lastVal?.mse, 6);
  ui.mValMae.textContent = fmt(state.lastVal?.mae, 6);
}

function renderMeta(cfg, info) {
  const lines = [
    `Task: regression`,
    `Model: MLP2 (${cfg.inDim} -> ${cfg.hiddenDim} -> 1)`,
    `Params: ${info.paramCount.toLocaleString()}`,
    `Optimizer: SGD`,
    `LR: ${cfg.lr}`,
    `Batch size: ${cfg.batchSize}`,
    `Train/Val: ${cfg.trainSamples} / ${cfg.valSamples}`,
    `Noise: ${cfg.noise}`,
    `Device: ${info.deviceName}`,
    `Limits.maxComputeWorkgroupSizeX: ${info.maxWgX}`,
  ];
  ui.meta.textContent = lines.join('\n');
}

async function evaluate(model, dataset, batchSize) {
  const pred = await model.predictCpuArray(dataset.x, dataset.inDim, batchSize);
  const n = Math.min(pred.length, dataset.y.length);
  let sse = 0;
  let sae = 0;
  for (let i = 0; i < n; i++) {
    const d = pred[i] - dataset.y[i];
    sse += d * d;
    sae += Math.abs(d);
  }
  return { mse: sse / n, mae: sae / n };
}

function downloadJson(name, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(a.href);
}

async function startTrain() {
  const cfg = getCfg();
  setRunning(true);
  ui.status.textContent = 'initializing...';
  state.lastTrainLoss = null;
  state.lastVal = null;
  updateMetrics();

  try {
    state.engine = await GpuEngine.create();
    state.ops = new Ops(state.engine);
    state.data = makeRegressionSplits(cfg);
    state.model = new MLP2(state.ops, {
      inDim: cfg.inDim,
      hiddenDim: cfg.hiddenDim,
      outDim: 1,
    });

    const deviceName =
      state.engine.adapterInfo?.description ||
      state.engine.adapterInfo?.device ||
      state.engine.adapterInfo?.vendor ||
      'Unknown';

    renderMeta(cfg, {
      deviceName,
      maxWgX: state.engine.device.limits.maxComputeWorkgroupSizeX,
      paramCount: state.model.paramCount(),
    });

    log('WebGPU device initialized', 'ok');
    log(`train formula: ${state.data.spec.formula}`);

    state.trainer = new Trainer({
      model: state.model,
      ops: state.ops,
      batchSize: cfg.batchSize,
      epochs: cfg.epochs,
      lr: cfg.lr,
      onEpoch: ({ epoch, loss }) => {
        state.lastTrainLoss = loss;
        updateMetrics();
        if (epoch % 10 === 0 || epoch === 1) {
          ui.status.textContent = `training... epoch ${epoch}/${cfg.epochs}`;
        }
      },
      onLog: (line) => log(line),
    });

    const t0 = performance.now();
    ui.status.textContent = 'training...';
    await state.trainer.train(state.data.train);

    const val = await evaluate(state.model, state.data.val, cfg.batchSize);
    state.lastVal = val;
    updateMetrics();

    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    ui.status.textContent = `done in ${dt}s`;
    log(`val mse ${val.mse.toFixed(6)} | val mae ${val.mae.toFixed(6)}`, 'ok');
    log(`training finished in ${dt}s`, 'ok');
  } catch (err) {
    ui.status.textContent = 'failed';
    log(String(err?.message || err), 'bad');
  } finally {
    setRunning(false);
  }
}

async function runTest() {
  if (!state.model || !state.data) return;
  const cfg = getCfg();
  ui.status.textContent = 'testing...';
  const val = await evaluate(state.model, state.data.val, cfg.batchSize);
  state.lastVal = val;
  updateMetrics();
  ui.status.textContent = 'ready';
  log(`test: val mse ${val.mse.toFixed(6)} | val mae ${val.mae.toFixed(6)}`, 'ok');
}

async function downloadModel() {
  if (!state.model) return;
  ui.status.textContent = 'exporting...';
  const snapshot = await state.model.exportWeights();
  downloadJson(`mlp2-${Date.now()}.json`, snapshot);
  ui.status.textContent = 'ready';
  log('model exported to json', 'ok');
}

ui.startBtn.addEventListener('click', startTrain);
ui.stopBtn.addEventListener('click', () => {
  if (state.trainer) {
    state.trainer.stop();
    ui.status.textContent = 'stop requested...';
    log('stop requested', 'warn-text');
  }
});
ui.testBtn.addEventListener('click', runTest);
ui.downloadBtn.addEventListener('click', downloadModel);
ui.clearBtn.addEventListener('click', () => {
  ui.log.textContent = '';
});

setRunning(false);
