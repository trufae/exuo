import { build } from 'esbuild';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';

// Reuse the published trace without loading or running any of the original UI.
export function readTrace() {
  const html = readFileSync('../doc/expert-graph-3d.html', 'utf8');
  return JSON.parse(html.split('<script id="observations" type="application/json">')[1].split('</script>')[0]);
}

if (process.argv[1] === import.meta.filename) {
  const bundle = await build({
    entryPoints: ['main.js'],
    bundle: true,
    write: false,
    minify: true,
    target: 'es2022',
    legalComments: 'inline',
  });
  const fonts = [
    ['orbitron', 800],
    ['jetbrains-mono', 500],
    ['barlow', 500],
    ['barlow', 600],
  ];
  const css = fonts
    .map(([name, weight]) => {
      const file = `node_modules/@fontsource/${name}/files/${name}-latin-${weight}-normal.woff2`;
      return `@font-face{font-family:${name};font-weight:${weight};src:url(data:font/woff2;base64,${readFileSync(file, 'base64')})}`;
    })
    .join('\n');
  const licenses = ['three/LICENSE', ...new Set(fonts.map(([name]) => '@fontsource/' + name + '/LICENSE'))]
    .map((path) => readFileSync('node_modules/' + path, 'utf8'))
    .join('\n');
  mkdirSync('dist', { recursive: true });
  const html = readFileSync('template.html', 'utf8')
    .replace('/*STYLE*/', () => css + readFileSync('style.css', 'utf8'))
    .replace('/*TRACE*/', () => JSON.stringify(readTrace()).replaceAll('<', '\\u003c'))
    .replace('/*APP*/', () => bundle.outputFiles[0].text.replace(/<\/script/gi, '<\\/script'));
  writeFileSync('dist/index.html', html + '\n<!--\n' + licenses + '\n-->');
}
