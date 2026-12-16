import * as T from 'three';
import { clamp } from './trace.js';

const up = new T.Vector3(0, 1, 0);
const midpoint = (a, b) => a.clone().lerp(b, 0.5);
// The hand-to-hand line determines two axes. Wrist direction supplies twist
// about the third. Project out the span to ignore wrist motion along it.
function wristDirection(inputs, axis) {
  const d = new T.Vector3();
  for (const { wrist } of inputs.values()) if (wrist) d.add(wrist);
  d.addScaledVector(axis, -d.dot(axis));
  return d.lengthSq() > 0.12 ? d.normalize() : null;
}

export function pinch(gap, held) {
  return gap < (held ? 0.032 : 0.019);
}

// All gesture distances are measured in the stationary XR reference space.
export class Gestures {
  held = new Map();
  pair = null;
  constructor(graph, action) {
    this.graph = graph;
    this.action = action;
  }
  clear() {
    this.held.clear();
    this.pair = null;
  }
  update(inputs, dt = 1 / 72) {
    const { graph, held, action } = this;
    const root = graph.root;
    const blend = 1 - Math.exp(-40 * dt);
    for (const [side, h] of held) {
      const current = inputs.get(side);
      if (current?.down) continue;
      held.delete(side);
      this.pair = null;
      // Loss of tracking must cancel a grab without firing a click.
      if (current && !h.mode) {
        const { id, button } = h.hit || {};
        if (button) action(button.key, button.value);
        else if (id !== undefined) action('expert', id);
      }
    }
    for (const [side, input] of inputs) {
      if (input.down && !held.has(side)) {
        const { pos, hit } = input;
        held.set(side, { start: pos.clone(), hit, origin: graph.moved.get(hit?.id)?.clone() || new T.Vector3() });
      }
    }
    if (held.size === 2) {
      const a = inputs.get('left').pos,
        b = inputs.get('right').pos;
      for (const h of held.values()) h.mode = 'pair';
      const span = b.clone().sub(a);
      const length = span.length();
      if (length < 0.085) {
        this.pair = null;
        return;
      }
      const axis = span.normalize(),
        center = midpoint(a, b);
      const wrist = wristDirection(inputs, axis);
      if (!this.pair) {
        this.pair = {
          axis,
          wrist,
          length,
          center,
          scale: root.scale.x,
          q: root.quaternion.clone(),
          position: root.position.clone(),
        };
        return;
      }
      const base = this.pair;
      const scale = clamp((base.scale * length) / base.length, 0.1, 1.3);
      // Accumulate small rotations rather than measuring from a fixed start.
      // This stays continuous through vertical spans and complete revolutions.
      const turn = new T.Quaternion().setFromUnitVectors(base.axis, axis);
      if (base.wrist && wrist) {
        const last = base.wrist.applyQuaternion(turn);
        const twist = Math.atan2(axis.dot(last.clone().cross(wrist)), last.dot(wrist));
        if (Math.abs(twist) < 0.6) turn.premultiply(new T.Quaternion().setFromAxisAngle(axis, twist));
      }
      base.axis = axis;
      base.wrist = wrist;
      base.q.premultiply(turn).normalize();
      // Rotate the network in place so turning it over never swings it behind the viewer.
      root.position.lerp(center.sub(base.center).add(base.position), blend);
      root.quaternion.slerp(base.q, blend);
      root.scale.setScalar(T.MathUtils.lerp(root.scale.x, scale, blend));
      return;
    }
    for (const [side, h] of held) {
      if (h.mode === 'pair' || h.hit?.panel) continue;
      const { pos } = inputs.get(side);
      const delta = pos.clone().sub(h.start);
      if (h.hit?.direct) {
        if (!h.mode && delta.length() < 0.018) continue;
        h.mode = 'node';
        graph.move(
          h.hit.id,
          delta
            .applyQuaternion(root.quaternion.clone().invert())
            .applyQuaternion(graph.content.quaternion.clone().invert())
            .divideScalar(root.scale.x)
            .add(h.origin),
        );
        continue;
      }
      const dx = delta.dot(graph.right);
      const dz = delta.dot(graph.right.clone().cross(up));
      const travel = Math.hypot(dx, dz);
      if (!h.mode && Math.max(travel, Math.abs(delta.y)) > 0.04) {
        h.mode = Math.abs(delta.y) > travel ? 'layer' : 'turn';
        h.steps = 0;
        h.rotation = root.quaternion.clone();
      }
      if (h.mode === 'layer') {
        const distance = delta.y - h.steps * 0.095;
        if (Math.abs(distance) > 0.078) {
          action(distance > 0 ? 'up' : 'down');
          h.steps += Math.sign(distance);
        }
      }
      if (h.mode === 'turn') {
        // Sweep to turn, pull toward the body to tip the top toward you.
        const yaw = new T.Quaternion().setFromAxisAngle(up, dx * 10);
        const pitch = new T.Quaternion().setFromAxisAngle(graph.right, dz * 10);
        root.quaternion.slerp(pitch.multiply(yaw).multiply(h.rotation), blend);
      }
    }
  }
}
