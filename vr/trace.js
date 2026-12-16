export const colors = ['#fa66b5', '#39edda', '#ffae52', '#9883ff', '#52adff', '#ccf367', '#ff7569'];
export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export const pad = (x) => String(x).padStart(2, '0');
export const piece = (text) =>
  text
    .replaceAll('\n', '↵')
    .replaceAll('\t', '⇥')
    .replace(/^ +$/, (s) => '·'.repeat(s.length))
    .trim() || '␣';

export class Trace {
  constructor({ samples, layers, experts, k, survivors }) {
    this.layers = layers;
    this.width = experts;
    this.count = layers * experts;
    this.samples = samples.map((s, i) => {
      const bytes = Uint8Array.from(atob(s.routes), (c) => c.charCodeAt(0));
      const hits = new Uint32Array(this.count);
      for (let j = 0; j < bytes.length; j++) hits[(Math.floor(j / k) % layers) * experts + bytes[j]]++;
      return {
        name: s.name,
        color: colors[i],
        hits,
        size: s.tokens.length,
        token: (p) => ({ text: piece(s.pieces[s.tokens[p]]), id: s.tokens[p] }),
        route: (p, l) => bytes.subarray((p * layers + l) * k, (p * layers + l + 1) * k),
      };
    });
    this.total = this.samples.reduce((a, s) => a + s.size, 0);
    this.hits = new Uint32Array(this.count);
    this.affinity = new Int8Array(this.count).fill(-1);
    for (let id = 0; id < this.count; id++) {
      let best = 0;
      this.samples.forEach((s, i) => {
        this.hits[id] += s.hits[id];
        const rate = s.hits[id] / s.size;
        if (rate > best) {
          best = rate;
          this.affinity[id] = i;
        }
      });
    }
    this.survivors = survivors;
    this.filter = -1;
    this.sample = 1;
    this.position = 6;
    this.layer = 26;
    this.id = this.layer * experts + 174;
    this.history = [];
    this.edges = true;
    this.path = true;
    this.galaxy = true;
    this.solo = false;
    this.playing = false;
    this.links = new Map();
    this.inspect();
  }

  get source() {
    return this.samples[this.sample];
  }
  get active() {
    return this.filter < 0 ? this.samples : [this.source];
  }
  get counts() {
    return this.filter < 0 ? this.hits : this.source.hits;
  }
  get size() {
    return this.filter < 0 ? this.total : this.source.size;
  }
  get expert() {
    return this.id % this.width;
  }
  get kept() {
    return this.survivors?.[this.layer].includes(this.expert);
  }
  get token() {
    return this.source.token(this.position);
  }
  route(l) {
    return Array.from(this.source.route(this.position, l), (e) => l * this.width + e);
  }
  name(id) {
    return 'L' + pad(Math.floor(id / this.width)) + ' · E' + (id % this.width);
  }

  describe(id) {
    const shared = this.shared[id];
    const value = id !== this.id && shared ? shared + ' shared' : this.counts[id] + ' hits';
    return this.name(id) + '   /   ' + value;
  }

  inspect() {
    // Count only incident pairs. Never allocate the 10,240² pair matrix.
    const shared = new Uint32Array(this.count);
    this.matches = [];
    for (const s of this.active) {
      for (let p = 0; p < s.size; p++) {
        if (!s.route(p, this.layer).includes(this.expert)) continue;
        this.matches.push({ sample: this.samples.indexOf(s), position: p });
        for (let l = 0; l < this.layers; l++) for (const e of s.route(p, l)) shared[l * this.width + e]++;
      }
    }
    this.shared = shared;
    const a = this.counts[this.id],
      n = this.size;
    this.peers = [];
    for (let id = 0; id < this.count; id++) {
      if (!shared[id] || id === this.id) continue;
      const b = this.counts[id],
        d = Math.sqrt(a * b * (n - a) * (n - b));
      this.peers.push({ id, shared: shared[id], phi: d ? (n * shared[id] - a * b) / d : null });
    }
    this.peers.sort((a, b) => b.shared - a.shared || (b.phi ?? -2) - (a.phi ?? -2));
    this.page = 0;
  }

  // A sparse backbone of measured co-selections within and between adjacent layers.
  backbone(layer) {
    if (this.links.has(layer)) return this.links.get(layer);
    const w = this.width,
      start = layer * w;
    const pairs = new Uint32Array(w * w * 2);
    for (const s of this.active) {
      for (let p = 0; p < s.size; p++) {
        const here = s.route(p, layer),
          above = layer + 1 < this.layers && s.route(p, layer + 1);
        for (const a of here) {
          const offset = a * w * 2;
          for (const b of here) if (a !== b) pairs[offset + b]++;
          if (above) for (const b of above) pairs[offset + w + b]++;
        }
      }
    }
    const links = [];
    for (let a = 0; a < w; a++) {
      for (let begin = 0; begin < 2 * w; begin += w) {
        let best = 0,
          target = -1;
        for (let b = begin; b < begin + w; b++) {
          const n = pairs[a * w * 2 + b];
          if (!n) continue;
          const score = n / Math.sqrt(this.counts[start + b]);
          if (score > best) {
            best = score;
            target = b;
          }
        }
        if (target >= 0) links.push([start + a, start + target]);
      }
    }
    this.links.set(layer, links);
    return links;
  }

  action(key, value) {
    const previous = this.id;
    switch (key) {
      case 'filter':
        this.filter = value;
        this.links.clear();
        if (value >= 0 && value !== this.sample) {
          this.sample = value;
          this.position = 0;
        }
        if (!this.counts[this.id]) this.id = this.route(this.layer)[0];
        break;
      case 'layer':
        this.layer = clamp(value, 0, this.layers - 1);
        if (this.layer === Math.floor(this.id / this.width)) return;
        this.id = this.route(this.layer)[0];
        break;
      case 'back':
        if (!this.history.length) return;
        this.id = this.history.pop();
        this.layer = Math.floor(this.id / this.width);
        break;
      case 'expert':
        this.id = value;
        this.layer = Math.floor(value / this.width);
        break;
      case 'match':
        Object.assign(this, this.matches[value]);
        this.playing = false;
        return;
      case 'position':
        this.position = (value + this.source.size) % this.source.size;
        if (!this.route(this.layer).includes(this.id)) this.id = this.route(this.layer)[0];
        break;
      case 'page':
        this.page = clamp(value, 0, Math.max(0, Math.ceil(this.peers.length / 4) - 1));
        return;
      case 'galaxy':
        this.galaxy = !this.galaxy;
        this.solo = false;
        return;
      case 'solo':
        this.solo = !this.solo;
        this.galaxy = false;
        return;
      case 'edges':
      case 'path':
      case 'playing':
        this[key] = !this[key];
        return;
      default:
        return;
    }
    if (previous !== this.id && key !== 'back' && !this.playing) {
      this.history.push(previous);
      if (this.history.length > 100) this.history.shift();
    }
    if (previous !== this.id || key === 'filter') this.inspect();
  }
}
