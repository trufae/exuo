import * as T from 'three';
import { panels } from './panels.js';
import { Gestures, pinch } from './gestures.js';

const V = T.Vector3,
  up = new V(0, 1, 0);
const fingers = ['thumb', 'index-finger', 'middle-finger', 'ring-finger', 'pinky-finger'];
const bones = fingers.map((name) => [
  'wrist',
  ...[
    'metacarpal',
    'phalanx-proximal',
    ...(name === 'thumb' ? [] : ['phalanx-intermediate']),
    'phalanx-distal',
    'tip',
  ].map((j) => name + '-' + j),
]);

// One draw for all finger joints, one for the bones. Joints stay in reference space.
class Pointer {
  constructor(parent, color) {
    this.group = new T.Group();
    parent.add(this.group);
    const mat = new T.MeshBasicMaterial({ color });
    this.joints = new T.InstancedMesh(new T.SphereGeometry(1, 8, 6), mat, 25);
    this.bones = new T.InstancedMesh(
      new T.CylinderGeometry(1, 1, 1, 6),
      new T.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.46,
      }),
      24,
    );
    this.joints.frustumCulled = this.bones.frustumCulled = false;
    this.line = new T.Line(
      new T.BufferGeometry().setFromPoints([new V(), new V()]),
      new T.LineBasicMaterial({ color, transparent: true, opacity: 0.66 }),
    );
    this.line.frustumCulled = false;
    this.cursor = new T.Mesh(new T.SphereGeometry(0.006, 12, 8), new T.MeshBasicMaterial({ color: 0xffffff }));
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 62;
    this.ctx = canvas.getContext('2d');
    const map = new T.CanvasTexture(canvas);
    map.colorSpace = T.SRGBColorSpace;
    this.tag = new T.Sprite(new T.SpriteMaterial({ map, depthTest: false, depthWrite: false }));
    this.tag.renderOrder = 10;
    this.group.add(this.line, this.cursor, this.joints, this.bones, this.tag);
    this.ray = new T.Raycaster();
    this.temp = new T.Object3D();
    this.poses = new Map();
    this.down = false;
  }
  track(frame, space, source) {
    this.group.visible = false;
    const pose = frame.getPose(source.targetRaySpace, space);
    if (!pose) return null;
    const matrix = new T.Matrix4().fromArray(pose.transform.matrix);
    const origin = new V().setFromMatrixPosition(matrix);
    const dir = new V(0, 0, -1).transformDirection(matrix);
    const { ray } = this.ray;
    if (this.tracked && source.hand) {
      ray.origin.lerp(origin, 0.55);
      ray.direction.lerp(dir, 0.35).normalize();
    } else this.ray.set(origin, dir);
    let pos, near, down;
    const { joints, bones: segments, temp, poses } = this;
    joints.count = segments.count = 0;
    if (source.hand) {
      poses.clear();
      for (const [name, joint] of source.hand) {
        const data = frame.getJointPose(joint, space);
        if (!data) continue;
        const p = new V().copy(data.transform.position);
        poses.set(name, p);
        temp.position.copy(p);
        temp.scale.setScalar(Math.min(data.radius || 0.007, 0.01) * 0.8);
        temp.updateMatrix();
        joints.setMatrixAt(joints.count++, temp.matrix);
      }
      const thumb = poses.get('thumb-tip'),
        index = poses.get('index-finger-tip');
      if (!thumb || !index) return null;
      for (const chain of bones)
        for (let j = 1; j < chain.length; j++) {
          const a = poses.get(chain[j - 1]),
            b = poses.get(chain[j]);
          if (!a || !b) continue;
          temp.position.copy(a).lerp(b, 0.5);
          temp.scale.set(0.004, a.distanceTo(b), 0.004);
          temp.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize());
          temp.updateMatrix();
          segments.setMatrixAt(segments.count++, temp.matrix);
        }
      joints.instanceMatrix.needsUpdate = segments.instanceMatrix.needsUpdate = true;
      pos = index.clone().lerp(thumb, 0.5);
      near = index;
      down = pinch(index.distanceTo(thumb), this.down);
    } else {
      const grip = source.gripSpace && frame.getPose(source.gripSpace, space);
      pos = grip ? new V().copy(grip.transform.position) : origin;
      near = origin;
      down = !!source.gamepad?.buttons[0]?.pressed || !!source.gamepad?.buttons[1]?.pressed;
    }
    this.tracked = true;
    this.group.visible = true;
    return { pos, near, down };
  }
  display(input, trace, watching) {
    if (!input) {
      this.down = this.tracked = this.group.visible = false;
      return;
    }
    this.down = input.down;
    const ray = this.ray.ray;
    const end = input.hit?.point || ray.at(1.25, new V());
    this.cursor.position.copy(end).addScaledVector(ray.direction, -0.006);
    this.cursor.scale.setScalar(this.down ? 1.45 : input.hit ? 1 : 0.52);
    this.cursor.material.color.set(input.hit ? 0xffffff : 0x50acbc);
    const attr = this.line.geometry.attributes.position;
    attr.setXYZ(0, ray.origin.x, ray.origin.y, ray.origin.z);
    attr.setXYZ(1, end.x, end.y, end.z);
    attr.needsUpdate = true;
    const hidePointer = watching && !input.hit?.panel && !input.down;
    this.cursor.visible = !hidePointer;
    this.line.visible = !hidePointer && !input.hit?.direct;
    this.tag.visible = !hidePointer && input.hit?.id !== undefined && !this.down;
    if (this.tag.visible) {
      const id = input.hit.id,
        c = this.ctx;
      const label = trace.describe(id);
      if (this.label !== label) {
        this.label = label;
        c.clearRect(0, 0, 320, 62);
        c.fillStyle = '#061325ee';
        c.beginPath();
        c.roundRect(0, 0, 320, 62, 12);
        c.fill();
        c.font = '600 29px barlow, sans-serif';
        c.fillStyle = '#a1ffef';
        c.textAlign = 'center';
        c.fillText(label, 160, 40, 298);
        this.tag.material.map.needsUpdate = true;
      }
      const size = Math.max(0.45, end.distanceTo(ray.origin));
      this.tag.scale.set(0.205 * size, 0.04 * size, 1);
      this.tag.position.copy(this.cursor.position).y += 0.046 * size;
    }
  }
}

export function headset({ renderer, scene, graph, trace, action, reset, unsupported }) {
  const anchors = new T.Group(),
    hands = new T.Group();
  scene.add(anchors, hands);
  anchors.visible = hands.visible = false;
  const pointers = { left: new Pointer(hands, 0x55ffdc), right: new Pointer(hands, 0xba9aff) };
  const view = { watch: false, spin: false };
  const { full, compact } = panels(anchors, trace, view);
  let screens = full;
  const gestures = new Gestures(graph, (key, value) => {
    if (key === 'watch') {
      view.watch = !view.watch;
      view.spin = view.watch;
      center();
    } else if (key === 'spin') {
      view.spin = !view.spin;
      update();
    } else action(key, value);
  });
  let pose = null,
    pending = false,
    stick = 0;
  graph.right = new V(1, 0, 0);
  function update() {
    if (anchors.visible) for (const panel of screens) panel.paint();
  }
  function center() {
    if (!pose) return;
    const matrix = new T.Matrix4().fromArray(pose.transform.matrix);
    const forward = new V(0, 0, -1).transformDirection(matrix).setY(0).normalize();
    anchors.position.setFromMatrixPosition(matrix);
    anchors.rotation.y = Math.atan2(-forward.x, -forward.z);
    anchors.updateMatrixWorld(true);
    graph.right.crossVectors(forward, up).normalize();
    if (!trace.galaxy) view.watch = view.spin = false;
    screens = view.watch ? compact : full;
    for (const screen of [...full, ...compact]) screen.mesh.visible = screens.includes(screen);
    if (view.watch) graph.root.position.set(0, 0.11, -1.12);
    else graph.root.position.set(0, trace.galaxy ? -0.045 : -0.1, -0.925);
    graph.root.position.applyMatrix4(anchors.matrixWorld);
    graph.root.scale.setScalar(view.watch ? 0.72 : trace.galaxy ? 0.44 : 0.395);
    graph.root.rotation.set(trace.galaxy ? 0.78 : 0.16, -2.72, 0, 'XYZ');
    graph.content.rotation.y = 0;
    graph.root.quaternion.premultiply(anchors.quaternion);
    graph.moved.clear();
    graph.rebuild();
    graph.root.updateMatrixWorld(true);
    gestures.clear();
    anchors.visible = hands.visible = true;
    update();
  }
  async function enter() {
    if (!navigator.xr || !window.isSecureContext)
      return unsupported('Immersive VR requires WebXR in a secure browser context.');
    let session;
    try {
      session = await navigator.xr.requestSession('immersive-vr', {
        optionalFeatures: ['hand-tracking', 'local-floor'],
      });
      renderer.xr.setFramebufferScaleFactor(0.95);
      await renderer.xr.setSession(session);
      pending = true;
    } catch (error) {
      if (session) await session.end().catch(() => {});
      unsupported(error.message);
    }
  }
  renderer.xr.addEventListener('sessionend', () => {
    anchors.visible = hands.visible = false;
    pose = null;
    view.watch = view.spin = false;
    graph.content.rotation.y = 0;
    gestures.clear();
    reset();
  });
  function frame(frame, dt) {
    const space = renderer.xr.getReferenceSpace();
    pose = frame.getViewerPose(space);
    const inputs = new Map();
    if (!pose || frame.session.visibilityState !== 'visible') {
      gestures.clear();
      hands.visible = false;
      return;
    }
    hands.visible = true;
    if (pending) {
      pending = false;
      center();
    }
    let axis = 0;
    for (const source of frame.session.inputSources) {
      const side = source.handedness,
        pointer = pointers[side];
      if (!pointer || source.targetRayMode !== 'tracked-pointer') continue;
      const input = pointer.track(frame, space, source);
      if (!input) continue;
      const panel = screens
        .map((s) => s.hit(pointer.ray))
        .filter(Boolean)
        .sort((a, b) => a.distance - b.distance)[0];
      const hit = graph.pick(pointer.ray.ray, input.near, true);
      input.hit = hit?.direct ? hit : panel || hit;
      if (input.down && !pointer.down && source.hand && !hit?.direct && pointer.hover) input.hit = pointer.hover;
      if (!input.down) pointer.hover = input.hit;
      inputs.set(side, input);
      const y = source.gamepad?.axes[3] || 0;
      if (Math.abs(y) > Math.abs(axis)) axis = y;
    }
    if (!stick && Math.abs(axis) > 0.68) {
      action(axis < 0 ? 'up' : 'down');
      stick = 1;
    }
    if (Math.abs(axis) < 0.35) stick = 0;
    for (const [side, pointer] of Object.entries(pointers)) {
      const input = inputs.get(side);
      if (!input) pointer.hover = null;
      pointer.display(input, trace, view.spin);
    }
    for (const screen of screens) {
      const over = [];
      for (const { hit } of inputs.values()) if (hit?.panel === screen && hit.button) over.push(hit.button.index);
      screen.highlight(over);
    }
    if (view.spin) {
      // Hold still while a user grabs or points and pinches at an expert.
      if ([...inputs.values()].some((input) => input.down && !input.hit?.panel)) {
        view.spin = false;
        update();
      } else graph.content.rotation.y += dt * 0.09;
    }
    gestures.update(inputs);
  }
  return { enter, frame, center, update };
}
