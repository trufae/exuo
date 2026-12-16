import { colors, pad, clamp } from './trace.js';

const paths = {
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2l-2 2v1m0 3v.2',
  full: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  vr: 'M6 5h12q4 0 4 5v6q0 3-4 3h-2l-3-3h-2l-3 3H6q-4 0-4-3v-6q0-5 4-5Zm1 6v2m10-2v2',
  up: 'm6 15 6-6 6 6',
  down: 'm6 9 6 6 6-6',
  prev: 'm15 6-6 6 6 6',
  next: 'm9 6 6 6-6 6',
  back: 'M9 4 3 10l6 6M3 10h12a6 6 0 0 1 0 12',
  reset: 'M3 4v6h6M3 10a9 9 0 1 1 2 8',
  layers: 'M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  scan: 'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0',
  links:
    'M10 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0M21 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M10 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0M10 7l5 4m0 2-5 4',
  filter:
    'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
  pulse: 'M1 12h6l3-9 4 18 3-9h6',
  play: 'M6 4v16l13-8z',
  pause: 'M6 4h3v16H6zM15 4h3v16h-3z',
  close: 'M5 5l14 14M19 5 5 19',
};
const svg = (key) =>
  `<svg viewBox="0 0 24 24" fill="${['play', 'pause'].includes(key) ? 'currentColor' : 'none'}" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
const dot = (color) => `<span class="dot" style="--c:${color}"></span>`;
const count = (n) => n.toLocaleString('en-US');
const percent = (n) => (n * 100).toFixed(1) + '%';
const $ = (s) => document.querySelector(s);
const escape = (s) => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');

export function ui(t, graph, action) {
  const dialog = $('dialog');
  const show = (html) => {
    $('#info').innerHTML = html;
    dialog.showModal();
  };
  const help = () =>
    show(`
    <h3>Explore the atlas</h3>
    <p><b>Galaxy</b> · All 10,240 experts sit on 40 separate layers. Layer 0 starts at the bottom, layer 39 at the top. The selected layer opens a gap above and below it. Toggle Galaxy or press G to switch between the full network and the stack around your selection.</p>
    <p><b>Quest</b> · Point and pinch to select. Pinch and lift or lower one hand to step layers. Sweep sideways to turn or pull toward you to tilt. Release and regrip to keep turning. Pinch near a node to pull it out. Pinch with both hands to move and resize the stack, raise one hand to roll it or turn both wrists to tip it over. Triggers work like pinches.</p>
    <p><b>Desktop</b> · Drag to orbit, scroll to zoom, Shift-drag to pan and Alt-drag to pull an expert. Use ↑ ↓ for layers, ← → for tokens, Space to play and R to recenter. On touchscreens use two fingers to zoom and pan.</p>
    <p><b>Read the graph</b> · Each point is a routed expert. Color shows its highest selection rate across samples. Size follows usage in the current filter. Mint rings trace the current token. The larger reticle marks your selection.</p>
    <p><b>Connections</b> · In Galaxy, the token path links each active expert to the nearest active expert on the next layer. In the stack, faint lines show frequent co-selections. Bright links lead to the selected expert’s top visible peers. Select a link to follow it. The inspector ranks all peers by shared positions. Hover for φ correlation.</p>
    <p>This recorded Qwen4 trace contains expert routing, not individual neuron activations. Co-selection does not establish a causal connection. Sample rates describe single documents.</p>`);
  const unsupported = (msg) =>
    show(
      `<h3>Open in Quest Browser</h3><p>${escape(msg)}</p><p>Run <b>make</b> in the vr directory and open the printed Wi-Fi HTTPS address in the headset. For USB, use <b>make usb</b> and <b>adb reverse tcp:5173 tcp:5173</b>, then open <b>http://localhost:5173</b>. Enable hand tracking and choose Enter VR.</p>`,
    );
  document.querySelectorAll('[data-icon]').forEach((el) => {
    el.insertAdjacentHTML('afterbegin', svg(el.dataset.icon));
    if (el.title) el.setAttribute('aria-label', el.title);
  });
  const ticks = Array.from({ length: t.layers }, (_, i) => {
    const el = document.createElement('div');
    $('#ruler').append(el);
    return el;
  });
  $('#ruler input').oninput = (e) => action('layer', +e.target.value);
  $('#seek').oninput = (e) => action('position', +e.target.value);
  document.addEventListener('click', (e) => {
    const button = e.target.closest('button');
    if (!button) return;
    const { key, value } = button.dataset;
    switch (key) {
      case 'left':
      case 'right':
        $('#' + (key === 'right' ? 'left' : 'right')).classList.remove('open');
        $('#' + key).classList.toggle('open');
        break;
      case 'help':
        help();
        break;
      case 'close':
        dialog.close();
        break;
      case 'full':
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen();
        break;
      case 'matches':
        show(
          `<h3>${t.name(t.id)} · ${t.matches.length} positions</h3>` +
            t.matches
              .map(({ sample, position }, i) => {
                const s = t.samples[sample];
                return `<button class="match" data-key="match" data-value="${i}">${dot(s.color)}${s.name} #${position + 1} <b>${escape(s.token(position).text)}</b></button>`;
              })
              .join(''),
        );
        break;
      default:
        if (key === 'match') dialog.close();
        action(key, Number(value));
    }
  });
  window.addEventListener('keydown', (e) => {
    if (dialog.open || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.target.matches('input') && e.key.startsWith('Arrow')) return;
    if (e.key === ' ' && e.target.matches('button:focus-visible')) return;
    const key = {
      ArrowDown: 'down',
      ArrowUp: 'up',
      ArrowLeft: 'prev',
      ArrowRight: 'next',
      ' ': 'play',
      r: 'reset',
      R: 'reset',
      g: 'galaxy',
      G: 'galaxy',
      '?': 'help',
    }[e.key];
    if (key) {
      e.preventDefault();
      if (key === 'help') help();
      else action(key);
    }
  });
  const update = () => {
    $('#level').textContent = pad(t.layer);
    $('#ruler input').value = t.layer;
    ticks.forEach((el, i) => (el.className = i === t.layer ? 'current' : i % 5 === 0 ? 'major' : ''));
    $('[data-key="down"]').disabled = !t.layer;
    $('[data-key="up"]').disabled = t.layer === t.layers - 1;
    $('[data-key="back"]').disabled = !t.history.length;
    $('#samples').innerHTML = [{ name: 'All samples', size: t.total }, ...t.samples]
      .map(
        (s, i) =>
          `<button data-key="filter" data-value="${i - 1}" class="${i - 1 === t.filter ? 'selected' : ''}" aria-pressed="${i - 1 === t.filter}">${i ? dot(s.color) : '<span class="dot" style="background:conic-gradient(' + colors.join(',') + ')"></span>'}${s.name}<small>${count(s.size)}</small></button>`,
      )
      .join('');
    $('#switches').innerHTML = Object.entries({
      galaxy: 'Galaxy',
      edges: 'Connections',
      path: 'Token path',
      solo: 'Single layer',
    })
      .map(
        ([k, label]) =>
          `<button data-key="${k}" aria-pressed="${t[k]}">${label}<span class="switch"></span></button>`,
      )
      .join('');
    $('#expert').innerHTML = `<div class="row">Expert ${t.expert}<span>L${pad(t.layer)}</span></div>
      <p>${count(t.counts[t.id])} hits · ${t.kept ? 'Kept' : 'Removed'} in trial</p>`;
    $('#rates').innerHTML = t.samples
      .map((s) => {
        const r = percent(s.hits[t.id] / s.size);
        return `<div class="row" title="${s.hits[t.id]} / ${s.size} positions"><span>${s.name}</span><div class="bar"><div style="width:${r};--c:${s.color}"></div></div><small>${r}</small></div>`;
      })
      .join('');
    $('#pairCount').textContent = count(t.peers.length);
    const pages = Math.ceil(t.peers.length / 4);
    $('#peers').innerHTML =
      t.peers
        .slice(t.page * 4, t.page * 4 + 4)
        .map(
          ({ id, shared, phi }) =>
            `<button title="${shared} shared positions · φ ${phi?.toFixed(3) ?? 'undefined'}" data-key="expert" data-value="${id}">${dot(colors[t.affinity[id]])}${t.name(id)}<small>${shared}</small>${svg('next')}</button>`,
        )
        .join('') +
      (pages
        ? `<div class="row"><button title="Previous peers" data-key="page" data-value="${t.page - 1}" ${!t.page ? 'disabled' : ''}>${svg('prev')}</button>${t.page + 1} / ${count(pages)}<button title="Next peers" data-key="page" data-value="${t.page + 1}" ${t.page + 1 >= pages ? 'disabled' : ''}>${svg('next')}</button></div>`
        : 'No shared positions');
    $('#matches').textContent = 'View tokens (' + count(t.matches.length) + ')';
    $('#matches').disabled = !t.matches.length;
    $('#positions').textContent = count(t.size);
    $('#source').textContent = t.source.name + ' · ID ' + t.token.id;
    $('#index').textContent = t.position + 1 + ' / ' + t.source.size;
    $('#play').innerHTML = svg(t.playing ? 'pause' : 'play');
    $('#seek').max = t.source.size - 1;
    $('#seek').value = t.position;
    const stream = $('#tokens');
    stream.innerHTML = '';
    for (let i = Math.max(0, t.position - 14); i <= Math.min(t.source.size - 1, t.position + 14); i++) {
      const b = document.createElement('button'),
        token = t.source.token(i);
      b.textContent = token.text;
      b.title = '#' + (i + 1) + ' · Token ID ' + token.id;
      b.dataset.key = 'position';
      b.dataset.value = i;
      if (i === t.position) b.className = 'selected';
      stream.append(b);
    }
    const selected = stream.querySelector('.selected');
    stream.scrollLeft = selected.offsetLeft + selected.offsetWidth / 2 - stream.clientWidth / 2;
    $('#labels').innerHTML = graph.layerLabels
      .map(({ l }) => `<span class="${l === t.layer ? 'active' : ''}">L${pad(l)}</span>`)
      .join('');
  };
  return { update, unsupported };
}
