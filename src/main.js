import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MetricHistory } from './diagnostics/MetricHistory.js';
import { EntityRenderer } from './render/EntityRenderer.js';
import './style.css';

const WORLD_SIZE = 100;
const canvas = document.querySelector('#scene');
const pauseButton = document.querySelector('#pause-button');
const resetViewButton = document.querySelector('#reset-view');
const status = document.querySelector('.status');
const statusLabel = document.querySelector('#status-label');
const fpsLabel = document.querySelector('#fps');
const drawCallsLabel = document.querySelector('#draw-calls');
const preyLabel = document.querySelector('#prey-count');
const predatorLabel = document.querySelector('#predator-count');
const foodLabel = document.querySelector('#food-count');
const consumedLabel = document.querySelector('#food-consumed');
const captureLabel = document.querySelector('#capture-count');
const failedAttackLabel = document.querySelector('#failed-attacks');
const preyBirthsLabel = document.querySelector('#prey-births');
const predatorBirthsLabel = document.querySelector('#predator-births');
const stepLabel = document.querySelector('#step-count');
const worldBounds = document.querySelector('#world-bounds');
const inspectorEmpty = document.querySelector('#inspector-empty');
const inspectorContent = document.querySelector('#inspector-content');
const agentName = document.querySelector('#agent-name');
const agentAlive = document.querySelector('#agent-alive');
const agentPosition = document.querySelector('#agent-position');
const agentVelocity = document.querySelector('#agent-velocity');
const agentEnergy = document.querySelector('#agent-energy');
const agentReward = document.querySelector('#agent-reward');
const agentAction = document.querySelector('#agent-action');
const agentCooldown = document.querySelector('#agent-cooldown');
const agentTraits = document.querySelector('#agent-traits');
const agentRecurrent = document.querySelector('#agent-recurrent');
const observationSize = document.querySelector('#observation-size');
const agentObservation = document.querySelector('#agent-observation');
const streamMode = document.querySelector('#stream-mode');
const policyName = document.querySelector('#policy-name');
const replayControls = document.querySelector('#replay-controls');
const replaySeek = document.querySelector('#replay-seek');
const replayFrame = document.querySelector('#replay-frame');
const liveControls = document.querySelector('#live-controls');
const preySlider = document.querySelector('#prey-slider');
const preySliderValue = document.querySelector('#prey-slider-value');
const predatorSlider = document.querySelector('#predator-slider');
const predatorSliderValue = document.querySelector('#predator-slider-value');
const foodSlider = document.querySelector('#food-slider');
const foodSliderValue = document.querySelector('#food-slider-value');
const worldSizeSlider = document.querySelector('#world-size-slider');
const worldSizeSliderValue = document.querySelector('#world-size-slider-value');
const applyLiveConfigButton = document.querySelector('#apply-live-config');
const metricChart = document.querySelector('#metric-chart');
const metricContext = metricChart.getContext('2d');

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07090c);
const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 1000);
const initialCameraPosition = new THREE.Vector3(135, 105, 150);
camera.position.copy(initialCameraPosition);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 75;
controls.maxDistance = 400;
controls.target.set(0, 0, 0);
controls.screenSpacePanning = true;

const worldVisuals = new THREE.Group();
scene.add(worldVisuals);
worldVisuals.add(new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(WORLD_SIZE, WORLD_SIZE, WORLD_SIZE)),
  new THREE.LineBasicMaterial({ color: 0x8b9bad, transparent: true, opacity: 0.86 }),
));
const grid = new THREE.GridHelper(WORLD_SIZE, 10, 0x34404d, 0x1d242d);
grid.position.y = -WORLD_SIZE / 2;
worldVisuals.add(grid);
const centerGrid = new THREE.GridHelper(WORLD_SIZE, 10, 0x283541, 0x171e25);
centerGrid.material.transparent = true;
centerGrid.material.opacity = 0.32;
worldVisuals.add(centerGrid);
const axes = new THREE.AxesHelper(13);
axes.position.set(-WORLD_SIZE / 2, -WORLD_SIZE / 2, -WORLD_SIZE / 2);
worldVisuals.add(axes);

const entityRenderer = new EntityRenderer(scene);
let socket;
let reconnectTimer;
let paused = false;
let seekingReplay = false;
let currentStreamMode = null;
const metricHistory = new MetricHistory();
let isAdjustingLiveControls = false;
const params = new URLSearchParams(window.location.search);
const websocketUrl = (() => {
  const explicit = params.get('ws');
  if (explicit) {
    return explicit.startsWith('ws://') || explicit.startsWith('wss://')
      ? explicit
      : `ws://${explicit}`;
  }
  const host = params.get('ws-host');
  const port = params.get('ws-port');
  if (host || port) {
    return `ws://${host ?? '127.0.0.1'}:${port ?? '8765'}`;
  }
  return 'ws://127.0.0.1:8765';
})();

function drawMetricChart() {
  const { width, height } = metricChart;
  metricContext.clearRect(0, 0, width, height);
  metricContext.strokeStyle = '#202832';
  metricContext.lineWidth = 1;
  for (let row = 1; row < 4; row += 1) {
    const y = (height * row) / 4;
    metricContext.beginPath();
    metricContext.moveTo(0, y);
    metricContext.lineTo(width, y);
    metricContext.stroke();
  }
  if (metricHistory.samples.length < 2) return;
  const maximum = Math.max(
    1,
    ...metricHistory.samples.flatMap(sample => [
      sample.prey, sample.predators, sample.food, sample.captures,
      sample.preyBirths, sample.predatorBirths,
    ]),
  );
  const series = [
    ['prey', '#51c6ff'],
    ['predators', '#ff667a'],
    ['food', '#73ff61'],
    ['captures', '#e0ab54'],
    ['preyBirths', '#b9eaff'],
    ['predatorBirths', '#ffbec7'],
  ];
  for (const [field, color] of series) {
    metricContext.strokeStyle = color;
    metricContext.lineWidth = 2;
    metricContext.beginPath();
    metricHistory.samples.forEach((sample, index) => {
      const x = (index / (metricHistory.samples.length - 1)) * width;
      const y = height - (sample[field] / maximum) * (height - 8) - 4;
      if (index === 0) metricContext.moveTo(x, y);
      else metricContext.lineTo(x, y);
    });
    metricContext.stroke();
  }
}

function updateStreamDiagnostics(frame) {
  const stream = frame.stream ?? { mode: 'live', policy: 'unknown' };
  if (stream.mode !== currentStreamMode) {
    currentStreamMode = stream.mode;
    metricHistory.clear();
  }
  streamMode.textContent = stream.mode.toUpperCase();
  policyName.textContent = String(stream.policy ?? 'unknown').toUpperCase();
  const size = Number(frame.world_size ?? WORLD_SIZE);
  worldVisuals.scale.setScalar(size / WORLD_SIZE);
  worldBounds.textContent = `${size} × ${size} × ${size}`;
  const preyCount = frame.prey.position.length;
  const predatorCount = frame.predators.position.length;
  const foodCount = frame.food.position.length;
  const replay = stream.mode === 'replay';
  replayControls.hidden = !replay;
  liveControls.hidden = replay;
  if (replay) {
    const maximum = Math.max(0, Number(stream.frame_count ?? 1) - 1);
    replaySeek.max = String(maximum);
    if (!seekingReplay) replaySeek.value = String(stream.frame ?? 0);
    replayFrame.textContent = `${stream.frame ?? 0} / ${maximum}`;
    setConnectionState('REPLAY', true);
  } else {
    if (!isAdjustingLiveControls) {
      preySliderValue.textContent = String(preyCount);
      predatorSliderValue.textContent = String(predatorCount);
      foodSliderValue.textContent = String(foodCount);
      worldSizeSliderValue.textContent = String(size);
      preySlider.value = String(preyCount);
      predatorSlider.value = String(predatorCount);
      foodSlider.value = String(foodCount);
      worldSizeSlider.value = String(size);
    }
  }
  metricHistory.push(frame);
  drawMetricChart();
}

function updateSliderLabel(input, output) {
  output.textContent = String(input.value);
}

function applyLiveConfig() {
  if (socket?.readyState !== WebSocket.OPEN) return;
  socket.send(JSON.stringify({
    command: 'reset',
    prey: Number(preySlider.value),
    predators: Number(predatorSlider.value),
    food: Number(foodSlider.value),
    world_size: Number(worldSizeSlider.value),
  }));
}

function formatNumber(value) {
  return Number.isFinite(value) ? value.toFixed(3) : '—';
}

function formatVector(value) {
  return Array.isArray(value) ? `[${value.map(formatNumber).join(', ')}]` : '—';
}

function updateInspector(inspection) {
  inspectorEmpty.hidden = Boolean(inspection);
  inspectorContent.hidden = !inspection;
  if (!inspection) return;
  agentName.textContent = `${inspection.type.toUpperCase()} #${inspection.id}`;
  agentAlive.textContent = inspection.alive ? 'ALIVE' : 'DEAD';
  agentAlive.classList.toggle('dead', !inspection.alive);
  agentPosition.textContent = formatVector(inspection.position);
  agentVelocity.textContent = formatVector(inspection.velocity);
  agentEnergy.textContent = formatNumber(inspection.energy);
  agentReward.textContent = formatNumber(inspection.reward);
  agentAction.textContent = formatVector(inspection.last_action);
  agentCooldown.textContent = inspection.attack_cooldown == null
    ? 'Unavailable'
    : formatNumber(inspection.attack_cooldown);
  agentTraits.textContent = inspection.traits == null
    ? 'Unavailable'
    : `speed ${formatNumber(inspection.traits.max_speed_multiplier)}, `
      + `size ${formatNumber(inspection.traits.radius_multiplier)}, `
      + `vision ${formatNumber(inspection.traits.vision_range_multiplier)}`;
  agentRecurrent.textContent = inspection.recurrent_state == null
    ? 'Not enabled'
    : JSON.stringify(inspection.recurrent_state);
  const observation = inspection.observation;
  observationSize.textContent = Array.isArray(observation) ? `(${observation.length})` : '';
  agentObservation.textContent = Array.isArray(observation)
    ? observation.map(formatNumber).join(', ')
    : 'Unavailable in recorded protocol-1 replay';
}

function setConnectionState(label, connected = false) {
  statusLabel.textContent = label;
  status.classList.toggle('paused', !connected);
}

function connect() {
  window.clearTimeout(reconnectTimer);
  setConnectionState('CONNECTING');
  socket = new WebSocket(websocketUrl);
  socket.addEventListener('open', () => setConnectionState('LIVE', true));
  socket.addEventListener('message', event => {
    const frame = JSON.parse(event.data);
    if (frame.protocol !== 1) return;
    entityRenderer.update(frame);
    preyLabel.textContent = frame.prey.position.length;
    predatorLabel.textContent = frame.predators.position.length;
    foodLabel.textContent = frame.food.position.length;
    consumedLabel.textContent = frame.metrics.food_consumed;
    captureLabel.textContent = frame.metrics.captures;
    failedAttackLabel.textContent = frame.metrics.failed_attacks;
    preyBirthsLabel.textContent = frame.metrics.prey_births ?? 0;
    predatorBirthsLabel.textContent = frame.metrics.predator_births ?? 0;
    stepLabel.textContent = frame.step;
    updateInspector(frame.inspection);
    updateStreamDiagnostics(frame);
  });
  socket.addEventListener('close', () => {
    setConnectionState('PYTHON OFFLINE');
    reconnectTimer = window.setTimeout(connect, 1500);
  });
  socket.addEventListener('error', () => socket.close());
}
connect();

replaySeek.addEventListener('pointerdown', () => { seekingReplay = true; });
replaySeek.addEventListener('pointerup', () => { seekingReplay = false; });
replaySeek.addEventListener('input', () => {
  replayFrame.textContent = `${replaySeek.value} / ${replaySeek.max}`;
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ command: 'seek', frame: Number(replaySeek.value) }));
  }
});
preySlider.addEventListener('pointerdown', () => { isAdjustingLiveControls = true; });
preySlider.addEventListener('pointerup', () => { isAdjustingLiveControls = false; });
predatorSlider.addEventListener('pointerdown', () => { isAdjustingLiveControls = true; });
predatorSlider.addEventListener('pointerup', () => { isAdjustingLiveControls = false; });
foodSlider.addEventListener('pointerdown', () => { isAdjustingLiveControls = true; });
foodSlider.addEventListener('pointerup', () => { isAdjustingLiveControls = false; });
worldSizeSlider.addEventListener('pointerdown', () => { isAdjustingLiveControls = true; });
worldSizeSlider.addEventListener('pointerup', () => { isAdjustingLiveControls = false; });
preySlider.addEventListener('input', () => updateSliderLabel(preySlider, preySliderValue));
predatorSlider.addEventListener('input', () => updateSliderLabel(predatorSlider, predatorSliderValue));
foodSlider.addEventListener('input', () => updateSliderLabel(foodSlider, foodSliderValue));
worldSizeSlider.addEventListener('input', () => updateSliderLabel(worldSizeSlider, worldSizeSliderValue));
applyLiveConfigButton.addEventListener('click', applyLiveConfig);

preySliderValue.textContent = preySlider.value;
predatorSliderValue.textContent = predatorSlider.value;
foodSliderValue.textContent = foodSlider.value;
worldSizeSliderValue.textContent = worldSizeSlider.value;

const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 2.2;
const pointer = new THREE.Vector2();
let pointerDown = null;
canvas.addEventListener('pointerdown', event => {
  if (event.button === 0) pointerDown = { x: event.clientX, y: event.clientY };
});
canvas.addEventListener('pointerup', event => {
  if (!pointerDown || event.button !== 0) return;
  const movement = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
  pointerDown = null;
  if (movement > 4) return;
  const bounds = canvas.getBoundingClientRect();
  pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
  pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const selection = entityRenderer.pick(raycaster);
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ command: 'select', ...(selection ?? {}) }));
  }
  if (!selection) updateInspector(null);
});

function resetView() {
  camera.position.copy(initialCameraPosition);
  controls.target.set(0, 0, 0);
  controls.update();
}
resetViewButton.addEventListener('click', resetView);
pauseButton.addEventListener('click', () => {
  paused = !paused;
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ command: paused ? 'pause' : 'resume' }));
  pauseButton.innerHTML = paused ? '<span>▶</span> RESUME' : '<span>Ⅱ</span> PAUSE';
});

window.addEventListener('resize', () => {
  renderer.setSize(window.innerWidth, window.innerHeight);
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
});

const clock = new THREE.Clock();
let frameCount = 0;
let fpsElapsed = 0;
function animate() {
  requestAnimationFrame(animate);
  const delta = clock.getDelta();
  controls.update();
  renderer.render(scene, camera);
  frameCount += 1;
  fpsElapsed += delta;
  if (fpsElapsed >= 0.5) {
    fpsLabel.textContent = `${Math.round(frameCount / fpsElapsed)} FPS`;
    drawCallsLabel.textContent = renderer.info.render.calls;
    frameCount = 0;
    fpsElapsed = 0;
  }
}
animate();
