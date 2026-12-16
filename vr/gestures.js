import * as T from 'three';
import { clamp } from './trace.js';

const up = new T.Vector3(0, 1, 0);
const midpoint = (a, b) => a.clone().lerp(b, 0.5);
const axis = (a, b) => b.clone().sub(a).setY(0);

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
  update(inputs) {
    const { graph, held, action } = this;
    const root = graph.root;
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
      const span = axis(a, b),
        center = midpoint(a, b);
      if (span.length() < 0.1) {
        this.pair = null;
        return;
      }
      if (!this.pair) {
        this.pair = {
          span,
          center,
          scale: root.scale.x,
          q: root.quaternion.clone(),
          position: root.position.clone(),
        };
        return;
      }
      const base = this.pair;
      const scale = clamp((base.scale * span.length()) / base.span.length(), 0.1, 1.3);
      const yaw = Math.atan2(base.span.z * span.x - base.span.x * span.z, base.span.dot(span));
      const turn = new T.Quaternion().setFromAxisAngle(up, yaw);
      // Keep the grabbed midpoint anchored while turning and spreading.
      const target = base.position
        .clone()
        .sub(base.center)
        .applyQuaternion(turn)
        .multiplyScalar(scale / base.scale)
        .add(center);
      root.position.lerp(target, 0.42);
      root.quaternion.slerp(turn.multiply(base.q), 0.42);
      root.scale.setScalar(T.MathUtils.lerp(root.scale.x, scale, 0.42));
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
      if (!h.mode && Math.max(Math.abs(dx), Math.abs(delta.y)) > 0.044) {
        h.mode = Math.abs(delta.y) > Math.abs(dx) ? 'layer' : 'turn';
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
      if (h.mode === 'turn')
        root.quaternion.copy(h.rotation).premultiply(new T.Quaternion().setFromAxisAngle(up, dx * 5));
    }
  }
}
