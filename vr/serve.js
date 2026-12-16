import http from 'node:http';
import https from 'node:https';
import { readFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { networkInterfaces } from 'node:os';
import { X509Certificate } from 'node:crypto';

const lan = !process.argv.includes('--local');
const port = Number(process.env.PORT || 5173);
const page = readFileSync('dist/index.html');
const serve = (req, res) => {
  if (req.url.split('?')[0] !== '/') return res.writeHead(404).end();
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(page);
};
const addresses = Object.values(networkInterfaces())
  .flat()
  .filter((a) => a.family === 'IPv4' && !a.internal)
  .map((a) => a.address);
function certificate() {
  const key = 'node_modules/.atlas-key.pem',
    cert = 'node_modules/.atlas-cert.pem';
  const ips = ['127.0.0.1', ...addresses];
  const cached = existsSync(cert) && new X509Certificate(readFileSync(cert));
  if (!existsSync(key) || !cached || Date.parse(cached.validTo) <= Date.now() || ips.some(ip => !cached.checkIP(ip))) {
    const san = ['DNS:localhost', ...ips.map((ip) => 'IP:' + ip)].join(',');
    execFileSync(
      'openssl',
      [
        'req',
        '-x509',
        '-newkey',
        'rsa:2048',
        '-nodes',
        '-days',
        '90',
        '-subj',
        '/CN=localhost',
        '-addext',
        'subjectAltName=' + san,
        '-keyout',
        key,
        '-out',
        cert,
      ],
      { stdio: 'ignore' },
    );
  }
  return { key: readFileSync(key), cert: readFileSync(cert) };
}
const server = lan ? https.createServer(certificate(), serve) : http.createServer(serve);
server.listen(port, lan ? '0.0.0.0' : '127.0.0.1', () => {
  if (lan) {
    console.log(`Listening on 0.0.0.0:${port}   https://localhost:${port}/`);
    for (const ip of addresses) console.log(`https://${ip}:${port}/`);
  } else console.log(`http://localhost:${port}/   Quest USB: adb reverse tcp:${port} tcp:${port}`);
});
