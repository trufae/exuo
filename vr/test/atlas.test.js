import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three';
import { readTrace } from '../build.js';
import { Trace } from '../trace.js';
import { Graph } from '../graph.js';
import { Gestures, pinch } from '../gestures.js';

const trace = () => new Trace(readTrace());
const v = (x, y, z = 0) => new T.Vector3(x, y, z);

test('published graph totals, pair and filtered peers', () => {
  const t = trace();
  assert.equal(t.count, 10240);
  assert.equal(t.total, 3394);
  assert.equal(t.hits.filter((x) => x > 0).length, 10023);
  t.action('expert', 26 * 256 + 193);
  assert.equal(t.matches.length, 254);
  assert.equal(t.peers.length, 6995);
  assert.equal(t.peers.find((p) => p.id === 34 * 256 + 62).shared, 211);
  assert.equal(t.kept, false);
  t.action('filter', 0);
  assert.equal(t.matches.length, 232);
  assert.equal(t.peers.length, 5841);
  t.action('match', 10);
  assert.ok(t.route(26).includes(t.id));
  t.action('expert', 34 * 256 + 62);
  assert.equal(t.kept, true);
  t.action('back');
  assert.equal(t.expert, 193);
});

test('each sample and layer selects a recorded route and edges', () => {
  const t = trace();
  for (let i = 0; i < t.samples.length; i++) {
    t.action('filter', i);
    t.action('position', -1);
    assert.equal(t.position, t.size - 1);
    for (let l = 0; l < t.layers; l++) {
      t.action('layer', l);
      assert.equal(t.layer, l);
      assert.ok(t.route(l).includes(t.id));
      assert.equal(t.route(l).length, 8);
    }
    t.action('layer', 40);
    assert.equal(t.layer, 39);
    const [a, b] = t.backbone(39)[0];
    t.action('expert', a);
    assert.ok(t.peers.find((p) => p.id === b));
    assert.ok(t.backbone(39).every(([a, b]) => a !== b && a < t.count && b < t.count));
  }
});

test('pinch hysteresis, direct manipulation, cancellation and layer steps', () => {
  assert.equal(pinch(0.025, false), false);
  assert.equal(pinch(0.025, true), true);
  const t = trace(),
    g = new Graph(new T.Scene(), t);
  g.right = v(1, 0);
  const events = [];
  const gestures = new Gestures(g, (...args) => events.push(args));
  const hand = (x, y, down = true, hit) => gestures.update(new Map([['left', { pos: v(x, y), down, hit }]]));
  const hit = { id: t.id, direct: true },
    before = g.visible.get(t.id).p.clone();
  hand(0, 0, true, hit);
  hand(0.1, 0.1);
  hand(0.1, 0.1, false);
  assert.ok(g.visible.get(t.id).p.distanceTo(before.clone().add(v(0.1, 0.1))) < 1e-6);
  assert.ok(g.incident.get(t.id).some(({ curve }) => curve.v0 === g.visible.get(t.id).p));
  hand(0, 0, true, hit);
  gestures.update(new Map());
  assert.deepEqual(events, []);
  hand(0, 0, true, hit);
  hand(0, 0, false);
  hand(0, 0);
  hand(0, 0.1);
  hand(0, 0.1, false);
  hand(0, 0);
  hand(0, -0.1);
  assert.deepEqual(events, [['expert', t.id], ['up'], ['down']]);
});

test('two pinches translate, rotate and scale without a release click', () => {
  const graph = { root: new T.Group(), moved: new Map(), right: v(1, 0) };
  graph.root.scale.setScalar(0.3);
  const gestures = new Gestures(graph, () => assert.fail('two-hand gesture became click'));
  const pair = (a, b) =>
    gestures.update(
      new Map([
        ['left', { pos: a, down: true }],
        ['right', { pos: b, down: true }],
      ]),
    );
  pair(v(-0.1, 0), v(0.1, 0));
  for (let i = 0; i < 30; i++) pair(v(0, 0.2, 0.2), v(0, 0.2, -0.2));
  assert.ok(Math.abs(graph.root.scale.x - 0.6) < 1e-5);
  assert.ok(Math.abs(graph.root.position.y - 0.2) < 1e-5);
  assert.ok(
    v(1, 0)
      .applyQuaternion(graph.root.quaternion)
      .distanceTo(v(0, 0, -1)) < 1e-5,
  );
  gestures.update(
    new Map([
      ['left', { down: false }],
      ['right', { down: false }],
    ]),
  );
});

test('galaxy separates all 40 decks and opens space around the active layer', () => {
  const t = trace();
  const g = new Graph(new T.Scene(), t);
  assert.equal(g.visible.size, 10240);
  assert.equal(g.points.geometry.attributes.position.count, t.count);
  const counts = new Uint16Array(t.layers);
  for (const [id, { p }] of g.visible) {
    const layer = Math.floor(id / t.width);
    assert.ok(Math.abs(p.y - g.heights[layer]) < 0.007);
    counts[layer]++;
  }
  assert.ok(counts.every((n) => n === 256));
  assert.ok(g.heights.at(-1) - g.heights[0] > 1.6);
  assert.ok(g.heights.every((y, l) => l === 0 || y - g.heights[l - 1] > 0.03));
  assert.ok(g.heights[t.layer + 1] - g.heights[t.layer - 1] > 0.23);
  for (const layer of [0, 39]) {
    t.action('layer', layer);
    g.rebuild();
    assert.equal(g.visible.size, t.count);
    assert.equal(g.content.position.y, 0);
    g.tick(1, 1);
    assert.ok(Math.abs(g.visible.get(0).p.y - g.heights[0]) < 0.007);
    assert.equal(g.points.geometry.attributes.kind.array.filter((k) => k > 0).length, 320);
    assert.equal(g.paths.length, 14);
  }
  t.action('filter', 0);
  g.rebuild();
  assert.equal(g.points.geometry.attributes.position.count, t.count);
  assert.ok(g.visible.size < t.count);
  const id = t.id;
  for (const [key, count] of [
    ['galaxy', 768],
    ['solo', 256],
    ['galaxy', 10240],
  ]) {
    t.action(key);
    g.rebuild();
    assert.equal(g.points.geometry.attributes.position.count, count);
    assert.equal(t.id, id);
    assert.ok(g.visible.has(id));
    assert.ok(!t.solo || !t.galaxy);
  }
});

test('two pinches can complete full yaw, pitch and roll turns without moving the center', () => {
  for (const axis of [v(0, 1), v(1, 0), v(0, 0, 1)]) {
    const graph = { root: new T.Group(), moved: new Map() };
    const center = v(0, 1.3, -1);
    graph.root.position.copy(center);
    const gestures = new Gestures(graph, () => assert.fail('rotation triggered another action'));
    for (let i = 0; i <= 180; i++) {
      const expected = new T.Quaternion().setFromAxisAngle(axis, (i * Math.PI) / 90);
      const hand = (x) => ({
        pos: v(x, 0)
          .applyQuaternion(expected)
          .add(v(0, 1.2, -0.4)),
        wrist: v(0, 0, -1).applyQuaternion(expected),
        down: true,
      });
      gestures.update(
        new Map([
          ['left', hand(-0.15)],
          ['right', hand(0.15)],
        ]),
      );
      assert.ok(graph.root.quaternion.angleTo(expected) < 0.06);
      assert.ok(graph.root.position.distanceTo(center) < 1e-6);
      assert.ok(Math.abs(graph.root.scale.x - 1) < 1e-6);
    }
  }
});

test('one hand can regrip and pitch the network through a full turn', () => {
  const graph = { root: new T.Group(), moved: new Map(), right: v(1, 0) };
  const gestures = new Gestures(graph, () => assert.fail('turn caused a layer change'));
  const hand = (z, down) => gestures.update(new Map([['left', { pos: v(0, 0, z), down }]]));
  for (let i = 0; i < 4; i++) {
    hand(0, true);
    for (let j = 0; j < 20; j++) hand(Math.PI / 20, true);
    hand(Math.PI / 20, false);
    const expected = new T.Quaternion().setFromAxisAngle(v(1, 0), ((i + 1) * Math.PI) / 2);
    assert.ok(graph.root.quaternion.angleTo(expected) < 0.001);
  }
});

test('matching experts move smoothly across views and interrupted transitions', () => {
  const t = trace(),
    g = new Graph(new T.Scene(), t);
  const id = t.id;
  const drawn = () =>
    new T.Vector3().fromBufferAttribute(g.points.geometry.attributes.position, id - g.points.first);
  const original = drawn();
  t.action('galaxy');
  g.rebuild();
  assert.ok(drawn().distanceTo(original) < 1e-6);
  const target = g.visible.get(id).p;
  g.tick(0.39, 0.39);
  const middle = drawn();
  assert.ok(middle.distanceTo(original.clone().lerp(target, 0.5)) < 1e-5);
  t.action('galaxy');
  g.rebuild();
  assert.ok(drawn().distanceTo(middle) < 1e-6);
  g.tick(2, 1);
  assert.ok(drawn().distanceTo(original) < 1e-6);
  assert.equal(g.motion, null);
  assert.equal(g.content.children.length, 4);
});
