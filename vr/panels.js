import * as T from 'three';
import { pad, colors } from './trace.js';

const mint = '#58ffe4',
  white = '#e8f4ff',
  pale = '#9fbad5';
const density = 1400; // texels per metre
export class Panel {
  constructor(parent, w, h, x, y, z, yaw, pitch, draw) {
    this.w = w;
    this.h = h;
    this.draw = draw;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    this.ctx = canvas.getContext('2d');
    this.map = new T.CanvasTexture(canvas);
    this.map.colorSpace = T.SRGBColorSpace;
    this.map.anisotropy = 4;
    this.mesh = new T.Mesh(
      new T.PlaneGeometry(w / density, h / density),
      new T.MeshBasicMaterial({ map: this.map, transparent: true, alphaTest: 0.1 }),
    );
    this.mesh.position.set(x, y, z);
    this.mesh.rotation.set(pitch, yaw, 0, 'YXZ');
    parent.add(this.mesh);
    this.hover = new Set();
    this.buttons = [];
  }
  rect(x, y, w, h, color, r = 10, stroke = false) {
    const c = this.ctx;
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    if (stroke) {
      c.strokeStyle = color;
      c.lineWidth = 3;
      c.stroke();
    } else {
      c.fillStyle = color;
      c.fill();
    }
  }
  text(label, x, y, size = 26, color = white, align = 'left', max = this.w) {
    const c = this.ctx;
    c.font = '600 ' + size + 'px barlow, sans-serif';
    c.fillStyle = color;
    c.textAlign = align;
    c.textBaseline = 'middle';
    c.fillText(label, x, y, max);
  }
  button(key, value, label, x, y, w, h, active = false, color = white) {
    const index = this.buttons.length;
    this.buttons.push({ key, value, x, y, w, h, index });
    const over = this.hover.has(index);
    this.rect(x, y, w, h, over ? '#195661' : active ? '#114047' : '#132639');
    if (over || active) this.rect(x, y, w, h, mint, 10, true);
    this.text(label, x + w / 2, y + h / 2, 28, active ? mint : color, 'center', w - 18);
  }
  paint() {
    this.buttons = [];
    this.ctx.clearRect(0, 0, this.w, this.h);
    this.rect(2, 2, this.w - 4, this.h - 4, '#091524f7', 22);
    this.rect(2, 2, this.w - 4, this.h - 4, '#366070', 22, true);
    this.draw(this);
    this.map.needsUpdate = true;
  }
  highlight(indices) {
    if (indices.length === this.hover.size && indices.every((i) => this.hover.has(i))) return;
    this.hover = new Set(indices);
    this.paint();
  }
  hit(raycaster) {
    const hit = raycaster.intersectObject(this.mesh, false)[0];
    if (!hit) return null;
    const x = hit.uv.x * this.w,
      y = (1 - hit.uv.y) * this.h;
    const button = this.buttons.find((b) => x >= b.x && x < b.x + b.w && y >= b.y && y < b.y + b.h);
    return { panel: this, point: hit.point, button, distance: hit.distance };
  }
}

export function panels(parent, t, view) {
  const left = new Panel(parent, 462, 892, -0.62, -0.09, -0.79, 0.65, 0, (p) => {
    p.text('EXUO   /   SAMPLES', 25, 44, 31, mint);
    ['All samples', ...t.samples.map((s) => s.name)].forEach((name, i) => {
      p.button('filter', i - 1, name, 22, 82 + i * 65, 418, 56, t.filter === i - 1);
      p.rect(46, 102 + i * 65, 16, 16, colors[i - 1] || mint);
    });
    p.button('edges', 0, 'Connections', 22, 616, 204, 62, t.edges);
    p.button('path', 0, 'Token path', 236, 616, 204, 62, t.path);
    p.button('galaxy', 0, 'Galaxy', 22, 690, 204, 62, t.galaxy);
    p.button('solo', 0, 'Single layer', 236, 690, 204, 62, t.solo);
    p.button('reset', 0, 'Recenter', 22, 797, 204, 66);
    p.button('exit', 0, 'Exit VR', 236, 797, 204, 66);
  });
  const right = new Panel(parent, 462, 892, 0.62, -0.09, -0.79, -0.65, 0, (p) => {
    p.text('EXPERT  ' + t.expert, 23, 48, 36, mint);
    p.button('back', 0, 'Back', 316, 20, 124, 56);
    p.text(
      'Layer ' +
        pad(t.layer) +
        '   /   ' +
        t.matches.length +
        ' hits   /   ' +
        (t.kept ? 'Kept' : 'Removed') +
        ' in trial',
      24,
      102,
      24,
      pale,
    );
    t.samples.forEach((s, i) => {
      const r = s.hits[t.id] / s.size,
        y = 156 + i * 40;
      p.text(s.name, 24, y);
      p.rect(145, y - 4, 188, 8, '#24394d');
      if (r) p.rect(145, y - 4, 188 * r, 8, s.color);
      p.text((r * 100).toFixed(1) + '%', 436, y, 24, pale, 'right');
    });
    p.text('CONNECTIONS', 24, 463, 26, mint);
    p.text('Shared', 435, 463, 24, pale, 'right');
    t.peers.slice(t.page * 4, t.page * 4 + 4).forEach(({ id, shared }, i) => {
      const y = 494 + i * 62;
      p.button('expert', id, t.name(id), 22, y, 418, 54);
      p.rect(45, y + 19, 16, 16, colors[t.affinity[id]]);
      p.text(String(shared), 420, y + 27, 24, pale, 'right');
    });
    p.button('page', t.page - 1, '‹', 22, 748, 85, 54);
    p.text((t.peers.length ? t.page + 1 : 0) + ' / ' + Math.ceil(t.peers.length / 4), 231, 775, 24, pale, 'center');
    p.button('page', t.page + 1, '›', 355, 748, 85, 54);
    if (t.matches.length) {
      let i = t.matches.findIndex((m) => m.sample === t.sample && m.position === t.position);
      p.button('match', (i + 1) % t.matches.length, 'Next matching token', 22, 814, 418, 58);
    }
  });
  const top = new Panel(parent, 822, 232, 0, 0.35, -0.98, 0, 0.33, (p) => {
    p.button('down', 0, '−', 22, 24, 90, 68);
    p.text('LAYER   ' + pad(t.layer) + '  /  39', 411, 58, 40, mint, 'center');
    p.button('up', 0, '+', 710, 24, 90, 68);
    for (let i = 0; i < 9; i++) {
      const l = Math.min(39, i * 5);
      p.button('layer', l, pad(l), 23 + i * 87, 101, 79, 56, t.layer === l);
    }
    if (t.galaxy) p.button('watch', 0, 'Watch galaxy   ·   Hide panels', 120, 166, 582, 54, false, mint);
    else p.text('Pinch + lift to step    ·    Two pinches to move, twist and zoom', 411, 193, 25, pale, 'center');
  });
  const bottom = new Panel(parent, 1240, 250, 0, -0.624, -0.88, 0, -0.61, (p) => {
    p.text(
      'TOKEN STREAM    /    ' + t.source.name + '    /    ' + (t.position + 1) + ' of ' + t.source.size,
      24,
      38,
      28,
      mint,
    );
    p.text('ID ' + t.token.id, 1210, 38, 26, pale, 'right');
    p.button('prev', 0, '‹', 20, 76, 80, 74);
    for (let i = -3; i <= 3; i++) {
      const pos = t.position + i;
      if (pos >= 0 && pos < t.source.size)
        p.button('position', pos, t.source.token(pos).text, 112 + (i + 3) * 129, 76, 120, 74, i === 0);
    }
    p.button('next', 0, '›', 1020, 76, 80, 74);
    p.button('play', 0, t.playing ? 'Pause' : 'Play', 1112, 76, 108, 74, t.playing);
    t.route(t.layer).forEach((id, i) =>
      p.button('expert', id, 'E' + (id % t.width), 20 + i * 151, 166, 141, 64, t.id === id),
    );
  });
  const compact = new Panel(parent, 630, 106, 0, -0.75, -0.91, 0, -0.69, (p) => {
    p.button('spin', 0, view.spin ? 'Pause spin' : 'Resume spin', 15, 15, 294, 76, view.spin);
    p.button('watch', 0, 'Show panels', 320, 15, 294, 76);
  });
  return { full: [left, right, top, bottom], compact: [compact] };
}
