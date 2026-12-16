import * as T from 'three';
import { colors, clamp } from './trace.js';

const V = T.Vector3,
  TAU = 2 * Math.PI;
const step = 0.325;
// Equal area per layer spreads out the crowded inner orbits.
const radiusAt = (layer, count) => Math.sqrt((layer + 1) / count);

function galaxyPosition(t, id) {
  const layer = Math.floor(id / t.width);
  const orbit = radiusAt(layer, t.layers);
  const r = Math.sqrt((layer + noise(id + 19)) / t.layers);
  const arm = t.affinity[id];
  const jitter = noise(id + 719) + noise(id + 1957) - 1;
  const angle =
    (arm < 0 ? noise(id) * TAU : (arm * TAU) / t.samples.length) +
    5.6 * Math.log(1 + r * 1.6) +
    jitter * (0.37 + 0.095 / orbit);
  const height = (noise(id + 418) + noise(id + 98) - 1) * (0.16 - 0.1 * r);
  return polar(r, angle, height + 0.052 * Math.sin(2 * angle + r * 4) * r);
}
const rgb = (hex) => new T.Color(hex).convertLinearToSRGB();
const palette = colors.map(rgb);
const ice = rgb('#52ffef'),
  dim = rgb('#586a89');
const noise = (n) => {
  const x = Math.sin(n * 132.386 + 71.61) * 3729.345;
  return x - Math.floor(x);
};
const additive = { transparent: true, blending: T.AdditiveBlending, depthWrite: false };

// The core and halo share one point sprite. Size is in model coordinates in both eyes.
function lights(points, stars = false) {
  const geo = new T.BufferGeometry();
  for (const [name, values, n] of [
    ['position', points.xyz, 3],
    ['tint', points.tint, 3],
    ['size', points.size, 1],
    ['kind', points.kind, 1],
  ])
    geo.setAttribute(name, new T.Float32BufferAttribute(values, n));
  const mat = new T.ShaderMaterial({
    ...additive,
    uniforms: { height: { value: 1 }, time: { value: 0 } },
    vertexShader: `
      attribute vec3 tint;
      attribute float size,kind;
      uniform float height,time;
      varying vec3 c;
      varying float mode;
      void main(){
        vec4 mv=modelViewMatrix*vec4(position,1.);
        gl_Position=projectionMatrix*mv;
        float diameter=size*length(modelViewMatrix[0].xyz)*height*projectionMatrix[1][1]*.5/-mv.z;
        gl_PointSize=clamp(diameter,${stars ? '2.' : '6.'},240.);
        mode=kind;
        c=tint*(.94+.06*sin(time*1.7+position.z*82.+position.x*53.));
      }`,
    fragmentShader: `
      varying vec3 c;
      varying float mode;
      void main(){
        vec2 uv=gl_PointCoord*2.-1.;
        float r=length(uv);
        if(mode<0.){
          gl_FragColor=vec4(c*exp(-5.*r*r)*(1.-smoothstep(.75,1.,r)),1.);
          return;
        }
        float core=1.-smoothstep(.125,.21,r);
        float glow=exp(-r*4.2)*(1.-smoothstep(.7,1.,r));
        vec3 col=c*(core*.84+glow*1.12)+c*c*pow(max(0.,1.-r*5.),2.)*.9;
        if(mode>0.){
          col+=c*(1.-smoothstep(.012,.042,abs(r-.34)));
          col+=vec3(.8)*core;
        }
        if(mode>1.){
          col+=vec3(.55,1.,.96)*(1.-smoothstep(.008,.025,abs(r-.63)));
          col+=vec3(.6,1.,1.)*step(min(abs(uv.x),abs(uv.y)),.015)*step(.51,r)*step(r,.8);
        }
        gl_FragColor=vec4(col,1.);
      }`,
  });
  const mesh = new T.Points(geo, mat),
    viewport = new T.Vector4();
  mesh.onBeforeRender = (renderer) => {
    mat.uniforms.height.value = renderer.getCurrentViewport(viewport).w;
  };
  mesh.frustumCulled = false;
  return mesh;
}
class Dots {
  xyz = [];
  tint = [];
  size = [];
  kind = [];
  add(p, c, s, k = 0) {
    this.xyz.push(p.x, p.y, p.z);
    this.tint.push(c.r, c.g, c.b);
    this.size.push(s);
    this.kind.push(k);
  }
}
class Filaments {
  xyz = [];
  tint = [];
  segment(a, b, c, d = c) {
    this.xyz.push(a.x, a.y, a.z, b.x, b.y, b.z);
    this.tint.push(c.r, c.g, c.b, d.r, d.g, d.b);
  }
  mesh() {
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(this.xyz, 3));
    geo.setAttribute('color', new T.Float32BufferAttribute(this.tint, 3));
    return new T.LineSegments(
      geo,
      new T.ShaderMaterial({
        ...additive,
        vertexColors: true,
        vertexShader: `varying vec3 c; void main(){c=color; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
        fragmentShader: `varying vec3 c; void main(){gl_FragColor=vec4(c,1.);}`,
      }),
    );
  }
}
const polar = (r, a, y) => new V(r * Math.cos(a), y, r * Math.sin(a));

export function environment(scene) {
  const sky = new T.Mesh(
    new T.SphereGeometry(32, 32, 24),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      vertexShader: `varying vec3 dir; void main(){dir=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec3 dir;
      void main(){
        vec3 p=normalize(dir);
        vec3 col=vec3(.009,.019,.046);
        col+=vec3(.005,.066,.094)*exp(-9.*abs(p.y+.06+p.x*.28));
        col+=vec3(.05,.022,.092)*exp(-16.*length(p.xy-vec2(.16,.02)));
        gl_FragColor=vec4(col,1.);
      }`,
    }),
  );
  sky.renderOrder = -10;
  scene.add(sky);
  const dust = new Dots();
  for (let i = 1; i <= 11500; i++) {
    const p = new V().setFromSphericalCoords(7 + noise(i) * 8, Math.acos(2 * noise(i + 9) - 1), noise(-i) * TAU);
    dust.add(
      p,
      (i % 2 ? ice : palette[3]).clone().multiplyScalar(0.15 + noise(i + 5) * 0.8),
      0.016 + noise(i * 2) * 0.08,
    );
  }
  const stars = lights(dust, true);
  scene.add(stars);
  const grid = new T.GridHelper(40, 100, 0x235974, 0x185474);
  grid.position.y = -1.85;
  grid.material.transparent = true;
  grid.material.opacity = 0.07;
  scene.add(grid);
  return (t) => {
    stars.material.uniforms.time.value = t;
  };
}

function bend(a, b, same, mid) {
  mid.copy(a).lerp(b, 0.5);
  if (same) mid.y += 0.05 + a.distanceTo(b) * 0.12;
  else {
    mid.x += (b.z - a.z) * 0.2;
    mid.z -= (b.x - a.x) * 0.2;
  }
  return mid;
}

export class Graph {
  root = new T.Group();
  content = new T.Group();
  moved = new Map();
  constructor(scene, trace) {
    this.trace = trace;
    this.root.add(this.content);
    scene.add(this.root);
    this.base = Array.from({ length: trace.count }, (_, id) => {
      // Perturb the sector and radius so the layer stays legible from above and edge-on.
      const sector = trace.affinity[id];
      const layer = Math.floor(id / trace.width);
      const r = 0.13 + 0.82 * Math.sqrt(noise(id + 1921));
      const a =
        ((sector < 0 ? noise(id) * 7 : sector) * TAU) / 7 + (noise(id) - 0.5) * 1.12 + r * 0.62 + layer * 0.125;
      return polar(r, a, 0.085 * (noise(id + 400) - 0.5) + 0.028 * Math.sin(a * 3 + layer));
    });
    this.galaxy = this.base.map((_, id) => galaxyPosition(trace, id));
    this.rebuild();
  }
  rebuild() {
    const t = this.trace,
      L = t.layer,
      w = t.width;
    if (t.galaxy || this.wasGalaxy) {
      this.content.position.y = 0;
    } else if (this.lastLayer !== undefined && L !== this.lastLayer) {
      this.content.position.y = clamp(this.content.position.y + (L - this.lastLayer) * step, -step, step);
    }
    if (t.galaxy !== this.wasGalaxy) {
      this.content.rotation.y = 0;
      this.moved.clear();
    }
    this.wasGalaxy = t.galaxy;
    this.lastLayer = L;
    for (const mesh of this.content.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.content.clear();
    const lines = new Filaments(),
      dots = new Dots(),
      particles = new Dots();
    this.visible = new Map();
    this.incident = new Map();
    this.flow = [];
    this.paths = [];
    this.layerLabels = [];
    const haze = new Dots();
    if (t.galaxy) haze.add(new V(), rgb('#bdaaff').multiplyScalar(0.52), 0.38, -1);
    const route = new Set();
    const radius = t.galaxy ? t.layers : t.solo ? 0 : 2;
    const min = Math.max(0, L - radius),
      max = Math.min(t.layers - 1, L + radius);
    const fade = (l) => (t.galaxy ? (l === L ? 1 : 0.59) : [1, 0.67, 0.4][Math.abs(l - L)]);
    const color = (id) => palette[t.affinity[id]] || dim;
    for (let l = min; l <= max; l++) {
      const y = t.galaxy ? 0 : (l - L) * step,
        focus = l === L,
        opacity = fade(l);
      if (t.path) for (const id of t.route(l)) route.add(id);
      const orbit = t.galaxy ? radiusAt(l, t.layers) : 1;
      if (!t.galaxy || focus) this.layerLabels.push({ l, y, orbit });
      const ring = rgb(focus ? '#3effea' : '#6295dc');
      for (let i = 0; i < 240; i++) {
        const a = (i / 240) * TAU,
          b = ((i + 1) / 240) * TAU;
        const arc = (r, strength) =>
          lines.segment(polar(r, a, y), polar(r, b, y), ring.clone().multiplyScalar(strength * opacity));
        if (t.galaxy) {
          arc(orbit, focus ? 0.96 : (l + 1) % 5 === 0 ? 0.21 : 0.065);
          if (focus && i % 3 === 0) arc(orbit + 0.013, 0.63);
          continue;
        }
        arc(1, focus ? 0.72 : 0.46);
        if ((i + l * 17) % 60 < 17) arc(1.038, focus ? 0.95 : 0.53);
        if (focus || i % 4 === 0)
          lines.segment(
            polar(1.01, a, y),
            polar(i % 10 === 0 ? 1.044 : 1.021, a, y),
            ring.clone().multiplyScalar(0.48 * opacity),
          );
        if (i % 3 === 0) arc(0.97, 0.32);
      }
      const arms = t.galaxy ? t.samples.map(() => ({ sum: new V(), count: 0 })) : null;
      for (let id = l * w; id < (l + 1) * w; id++) {
        const p = (t.galaxy ? this.galaxy : this.base)[id].clone();
        p.y += y;
        if (this.moved.has(id)) p.add(this.moved.get(id));
        const active = !!t.counts[id] || t.filter < 0;
        const arm = arms?.[t.affinity[id]];
        if (arm && active) {
          arm.sum.add(p);
          arm.count++;
        }
        const k = id === t.id ? 2 : route.has(id) ? 1 : 0;
        const intensity = active ? opacity : opacity * 0.115;
        const size = 0.046 + noise(id + 58) * 0.04 + 0.17 * Math.sqrt(t.counts[id] / t.size);
        const c = k ? ice : color(id);
        const diameter = t.galaxy
          ? k === 2
            ? 0.15
            : k
              ? focus
                ? 0.064
                : 0.03
              : size * (focus ? 0.55 : 0.36)
          : k === 2
            ? 0.21
            : k
              ? 0.1
              : size;
        dots.add(p, c.clone().multiplyScalar(k === 2 ? 1.3 : k ? Math.max(0.7, opacity) : intensity), diameter, k);
        if (active || k) this.visible.set(id, { p, diameter, index: dots.size.length - 1 });
      }
      // Diffuse light at each arm's centroid adds depth without adding selectable stars.
      arms?.forEach(({ sum, count }, i) => {
        if (count)
          haze.add(
            sum.divideScalar(count),
            palette[i].clone().multiplyScalar(0.009 * Math.sqrt(count)),
            0.26 + orbit * 0.16,
            -1,
          );
      });
    }
    const connect = (a, b, kind) => {
      const A = this.visible.get(a)?.p,
        B = this.visible.get(b)?.p;
      if (!A || !B) return;
      const weight = Math.min(fade(Math.floor(a / w)), fade(Math.floor(b / w)));
      const same = Math.floor(a / w) === Math.floor(b / w);
      const scale = kind === 2 ? 0.53 : kind === 1 ? (t.galaxy ? 0.24 : 0.125) : same ? 0.195 : 0.091;
      const c = (kind ? ice : color(a)).clone().multiplyScalar(scale * weight);
      const d = (kind ? ice : color(b)).clone().multiplyScalar(scale * weight);
      const mid = bend(A, B, same, new V());
      const curve = new T.QuadraticBezierCurve3(A, mid, B);
      const steps = kind === 2 || (kind && !t.galaxy) ? 16 : 6;
      const edge = { curve, steps, offset: lines.xyz.length / 3, same };
      for (const id of [a, b]) {
        if (!this.incident.has(id)) this.incident.set(id, []);
        this.incident.get(id).push(edge);
      }
      let prev = A;
      for (let j = 1; j <= steps; j++) {
        const q = curve.getPoint(j / steps);
        lines.segment(prev, q, c.clone().lerp(d, (j - 1) / steps), c.clone().lerp(d, j / steps));
        prev = q;
      }
      if (kind === 2 || (kind === 1 && (a + b) % 5 === 0)) {
        this.flow.push(curve);
        particles.add(A, ice, t.galaxy ? 0.024 : 0.034);
      }
      if (kind === 2) this.paths.push({ id: b, curve });
    };
    if (t.edges) {
      if (!t.galaxy) {
        for (let l = min; l <= max; l++) for (const [a, b] of t.backbone(l)) connect(a, b, 0);
      }
      for (const { id } of t.peers.filter((x) => this.visible.has(x.id)).slice(0, 14)) connect(t.id, id, 2);
    }
    if (t.path) {
      for (let l = min; l < max; l++) {
        const next = t.route(l + 1);
        for (const a of t.route(l)) {
          if (t.galaxy) {
            // Trace one short segment per token hit instead of crossing the core 2,496 times.
            const p = this.visible.get(a).p;
            const distance = (id) => p.distanceToSquared(this.visible.get(id).p);
            connect(
              a,
              next.reduce((best, id) => (distance(id) < distance(best) ? id : best)),
              1,
            );
          } else for (const b of next) connect(a, b, 1);
        }
      }
    }
    this.points = lights(dots);
    this.sparks = lights(particles);
    this.lines = lines.mesh();
    this.lines.frustumCulled = false;
    this.content.add(this.lines, this.points, this.sparks);
    if (t.galaxy) this.content.add(lights(haze));
  }
  // While grabbing, refit only the curves incident to this expert.
  move(id, offset) {
    const node = this.visible.get(id);
    if (!node) return;
    this.moved.set(id, offset);
    const p = node.p.copy(this.trace.galaxy ? this.galaxy[id] : this.base[id]).add(offset);
    if (!this.trace.galaxy) p.y += (Math.floor(id / this.trace.width) - this.trace.layer) * step;
    const points = this.points.geometry.attributes.position;
    points.setXYZ(node.index, p.x, p.y, p.z);
    points.needsUpdate = true;
    const vertices = this.lines.geometry.attributes.position;
    for (const { curve, steps, offset, same } of this.incident.get(id) || []) {
      const { v0: a, v1: mid, v2: b } = curve;
      bend(a, b, same, mid);
      let prev = a;
      for (let j = 1; j <= steps; j++) {
        const q = curve.getPoint(j / steps);
        const i = offset + (j - 1) * 2;
        vertices.setXYZ(i, prev.x, prev.y, prev.z);
        vertices.setXYZ(i + 1, q.x, q.y, q.z);
        prev = q;
      }
    }
    vertices.needsUpdate = true;
  }
  tick(time, dt) {
    this.content.position.y *= Math.exp(-dt * 12);
    this.points.material.uniforms.time.value = time;
    const attr = this.sparks.geometry.attributes.position;
    for (let i = 0; i < this.flow.length; i++) {
      const p = this.flow[i].getPoint((i * 0.371 + time * 0.42) % 1);
      attr.setXYZ(i, p.x, p.y, p.z);
    }
    attr.needsUpdate = true;
    this.root.updateMatrixWorld(true);
  }
  // Work in graph space so the same test works at any two-hand zoom.
  pick(worldRay, nearPoint = null, xr = false) {
    const inverse = this.content.matrixWorld.clone().invert();
    const ray = worldRay.clone().applyMatrix4(inverse);
    const near = nearPoint?.clone().applyMatrix4(inverse);
    let best = Infinity,
      hit = null;
    const test = (id, p, distance, priority, direct = false) => {
      const score = distance * priority;
      if (distance <= 1 && (score < best || (direct && !hit?.direct))) {
        best = score;
        hit = { id, direct, point: p.clone().applyMatrix4(this.content.matrixWorld) };
      }
    };
    const delta = new V();
    // Avoid allocating an iterator pair per star, per hand, per frame.
    this.visible.forEach(({ p, diameter }, id) => {
      const focused = Math.floor(id / this.trace.width) === this.trace.layer;
      if (near) {
        const dist = near.distanceTo(p) * this.root.scale.x;
        if (dist < 0.032) {
          test(id, p, dist / 0.032, 0.01, true);
          return;
        }
      }
      const z = delta.subVectors(p, ray.origin).dot(ray.direction);
      if (z <= 0) return;
      const r = Math.max(diameter * 0.135, z * (xr ? 0.016 : 0.004));
      if (!hit?.direct) test(id, p, Math.sqrt(ray.distanceSqToPoint(p)) / r, focused ? 1 : 1.65);
    });
    if (!hit) {
      const a = new V(),
        b = new V(),
        closest = new V();
      for (const { id, curve } of this.paths) {
        curve.getPoint(0, a);
        for (let i = 1; i <= 12; i++) {
          curve.getPoint(i / 12, b);
          const d = ray.distanceSqToSegment(a, b, null, closest);
          test(id, closest, Math.sqrt(d) / (xr ? 0.011 : 0.005), 1);
          a.copy(b);
        }
      }
    }
    return hit;
  }
}
