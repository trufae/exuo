import * as T from 'three';
import { Trace, clamp } from './trace.js';
import { Graph, environment } from './graph.js';
import { ui } from './ui.js';
import { headset } from './xr.js';

const canvas = document.querySelector('#scene');
const trace = new Trace(JSON.parse(document.querySelector('#observations').textContent));
const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local');
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(38, 1, 0.018, 60);
const sky = environment(scene),
  graph = new Graph(scene, trace);
const hud = ui(trace, graph, action);
renderer.xr.addEventListener('sessionstart', () => document.body.classList.add('in-vr'));
renderer.xr.addEventListener('sessionend', () => document.body.classList.remove('in-vr'));
const xr = headset({ renderer, camera, scene, graph, trace, action, reset, unsupported: hud.unsupported });
const tip = document.querySelector('#tip');
const pan = new T.Vector3();
let zoom = 1,
  pitch = 0.225,
  yaw = -2.72,
  last = 0,
  nextToken = 0;
function reset() {
  graph.moved.clear();
  zoom = 1;
  pitch = trace.galaxy ? 0.84 : 0.225;
  yaw = -2.72;
  pan.set(0, 0, 0);
  camera.fov = 38;
  camera.position.set(0, 0, 3.8);
  camera.quaternion.identity();
  camera.updateMatrixWorld();
  graph.rebuild();
  resize();
}
function placeGraph() {
  graph.root.position.copy(pan);
  if (innerHeight > 620) graph.root.position.y += trace.galaxy ? 0.14 : 0.038;
}
function resize() {
  if (renderer.xr.isPresenting) return;
  const w = innerWidth,
    h = innerHeight;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  const wide = w > 1020 && h > 620;
  const width = wide ? w - 2 * clamp(w * 0.17, 212, 282) - w * 0.055 : w * 0.91;
  const available = h - (h <= 500 ? 116 : h <= 820 ? 230 : 285);
  const diameter = trace.galaxy
    ? Math.min(width * 0.91, available * 1.16)
    : Math.min(width * (wide ? 0.82 : 0.92), available * 1.01);
  graph.root.scale.setScalar((Math.max(100, diameter) / h) * 3.8 * Math.tan((19 * Math.PI) / 180) * zoom);
  placeGraph();
  graph.root.rotation.set(pitch, yaw, 0, 'XYZ');
  hud.update();
}
window.addEventListener('resize', resize);
document.fonts.ready.then(resize);
function action(key, value) {
  tip.hidden = true;
  if (key === 'vr') return xr.enter();
  if (key === 'reset') return renderer.xr.isPresenting ? xr.center() : reset();
  if (key === 'exit') return renderer.xr.getSession()?.end();
  if (key === 'up' || key === 'down') {
    value = trace.layer + (key === 'up' ? 1 : -1);
    key = 'layer';
  }
  if (key === 'play') {
    key = 'playing';
    nextToken = performance.now() + 900;
  }
  if (key === 'next' || key === 'prev') {
    value = trace.position + (key === 'next' ? 1 : -1);
    key = 'position';
  }
  const galaxy = trace.galaxy;
  trace.action(key, value);
  if (galaxy !== trace.galaxy) return renderer.xr.isPresenting ? xr.center() : reset();
  if (!['page', 'playing'].includes(key)) graph.rebuild();
  if (renderer.xr.isPresenting) {
    document.querySelector('#level').textContent = String(trace.layer).padStart(2, '0');
    xr.update();
  } else hud.update();
}
const raycaster = new T.Raycaster();
const rayAt = (x, y) => {
  raycaster.setFromCamera({ x: (x / innerWidth) * 2 - 1, y: 1 - (y / innerHeight) * 2 }, camera);
  return raycaster.ray;
};
const fingers = new Map();
let drag = null;
function begin(e) {
  if (renderer.xr.isPresenting) return;
  document.querySelectorAll('aside.open').forEach((el) => el.classList.remove('open'));
  canvas.setPointerCapture(e.pointerId);
  const p = new T.Vector2(e.clientX, e.clientY);
  fingers.set(e.pointerId, p);
  const hit = graph.pick(rayAt(p.x, p.y));
  drag = {
    start: p.clone(),
    hit,
    offset: graph.moved.get(hit?.id)?.clone() || new T.Vector3(),
    moved: fingers.size > 1,
  };
  tip.hidden = true;
}
function move(e) {
  if (renderer.xr.isPresenting) return;
  const p = new T.Vector2(e.clientX, e.clientY);
  const old = fingers.get(e.pointerId);
  if (!old) {
    const hit = graph.pick(rayAt(p.x, p.y));
    canvas.style.cursor = hit ? 'pointer' : 'grab';
    tip.hidden = !hit;
    if (hit) {
      tip.style.left = p.x + 16 + 'px';
      tip.style.top = p.y + 13 + 'px';
      tip.textContent = trace.describe(hit.id);
    }
    return;
  }
  if (!drag) return;
  const d = p.clone().sub(old);
  const factor = (2 * 3.8 * Math.tan((19 * Math.PI) / 180)) / innerHeight;
  if (p.distanceTo(drag.start) > 4) drag.moved = true;
  if (fingers.size > 1) {
    const other = Array.from(fingers.values()).find((q) => q !== old);
    zoom = clamp((zoom * p.distanceTo(other)) / Math.max(old.distanceTo(other), 1), 0.35, 3.5);
    pan.add(new T.Vector3(d.x, -d.y, 0).multiplyScalar(factor * 0.5));
    resize();
  } else if (e.altKey && drag.hit) {
    const offset = new T.Vector3(p.x - drag.start.x, drag.start.y - p.y, 0)
      .applyQuaternion(graph.root.quaternion.clone().invert())
      .multiplyScalar(factor / graph.root.scale.x);
    graph.move(drag.hit.id, offset.add(drag.offset));
  } else if (e.shiftKey || e.buttons === 2) {
    pan.add(new T.Vector3(d.x, -d.y, 0).multiplyScalar(factor));
    placeGraph();
  } else {
    yaw += d.x * 0.006;
    pitch = clamp(pitch + d.y * 0.006, -1.55, 1.55);
    graph.root.rotation.set(pitch, yaw, 0, 'XYZ');
  }
  old.copy(p);
}
canvas.addEventListener('pointerdown', begin);
canvas.addEventListener('pointermove', move);
canvas.addEventListener('pointerleave', () => (tip.hidden = true));
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
for (const event of ['pointerup', 'pointercancel'])
  canvas.addEventListener(event, (e) => {
    if (event === 'pointerup' && drag && !drag.moved && drag.hit) action('expert', drag.hit.id);
    fingers.delete(e.pointerId);
    if (!fingers.size) drag = null;
  });
canvas.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    if (e.shiftKey) action(e.deltaY < 0 ? 'up' : 'down');
    else {
      zoom = clamp(zoom * Math.exp(-e.deltaY * 0.0012), 0.35, 3.5);
      resize();
    }
  },
  { passive: false },
);

const labels = document.querySelector('#labels');
function projectLabels() {
  const localRight = new T.Vector3(1, 0, 0).applyQuaternion(graph.root.quaternion.clone().invert());
  graph.layerLabels.forEach(({ y, orbit }, i) => {
    const p = localRight
      .clone()
      .multiplyScalar(orbit + 0.055)
      .setY(y)
      .applyMatrix4(graph.content.matrixWorld)
      .project(camera);
    const label = labels.children[i];
    label.style.left = ((p.x + 1) * innerWidth) / 2 + 'px';
    label.style.top = ((1 - p.y) * innerHeight) / 2 + 'px';
    label.hidden = Math.abs(pitch) > 1.2;
  });
}
reset();
renderer.setAnimationLoop((time, frame) => {
  const dt = clamp((time - last) / 1000, 0, 0.1);
  last = time;
  if (trace.playing && time > nextToken) {
    action('next');
    nextToken = time + 900;
  }
  if (frame && renderer.xr.isPresenting) xr.frame(frame, dt);
  graph.tick(time * 0.001, dt);
  if (!renderer.xr.isPresenting) projectLabels();
  sky(time * 0.001);
  renderer.render(scene, camera);
});
