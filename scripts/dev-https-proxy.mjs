import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const CERT_DIR = path.join(PROJECT_ROOT, '.dev-certs');
const CERT_PATH = path.join(CERT_DIR, 'dev-cert.pem');
const KEY_PATH = path.join(CERT_DIR, 'dev-key.pem');
const META_PATH = path.join(CERT_DIR, 'san-meta.json');
const ACTIVE_VITE_PORT_PATH = path.join(CERT_DIR, 'active-vite-port.txt');
const ACTIVE_HTTPS_PORT_PATH = path.join(CERT_DIR, 'active-https-port.txt');

const DEFAULT_VITE_PORT = Number(process.env.VITE_PORT || 5173);
const HTTPS_PORT = Number(process.env.HTTPS_PORT || 5443);

function resolveActiveVitePort() {
  if (process.env.VITE_PORT) {
    return Number(process.env.VITE_PORT);
  }
  try {
    const raw = fs.readFileSync(ACTIVE_VITE_PORT_PATH, 'utf8').trim();
    const parsed = Number(raw);
    if (Number.isInteger(parsed) && parsed > 0 && parsed < 65536) {
      return parsed;
    }
  } catch {
    // Varsayılan Vite portunu kullan
  }
  return DEFAULT_VITE_PORT;
}

// --- Saf Node.js ASN.1 DER X.509 v3 SAN Sertifika Üreticisi ---
function encodeLength(len) {
  if (len < 0x80) return Buffer.from([len]);
  const bytes = [];
  let n = len;
  while (n > 0) {
    bytes.unshift(n & 0xff);
    n >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag, content) {
  const buf = Buffer.isBuffer(content) ? content : Buffer.from(content);
  return Buffer.concat([Buffer.from([tag]), encodeLength(buf.length), buf]);
}

function derSeq(items) {
  return derTag(0x30, Buffer.concat(items));
}

function derSet(items) {
  return derTag(0x31, Buffer.concat(items));
}

function derInt(value) {
  let buf;
  if (typeof value === 'number') {
    if (value === 0) {
      buf = Buffer.from([0]);
    } else {
      const arr = [];
      let n = value;
      while (n > 0) {
        arr.unshift(n & 0xff);
        n >>= 8;
      }
      buf = Buffer.from(arr);
    }
  } else {
    buf = Buffer.from(value);
  }
  // Pozitif işaret biti koruması
  while (buf.length > 1 && buf[0] === 0 && (buf[1] & 0x80) === 0) {
    buf = buf.subarray(1);
  }
  if ((buf[0] & 0x80) !== 0) {
    buf = Buffer.concat([Buffer.from([0x00]), buf]);
  }
  return derTag(0x02, buf);
}

function derBitString(buf) {
  return derTag(0x03, Buffer.concat([Buffer.from([0x00]), buf]));
}

function derOctetString(buf) {
  return derTag(0x04, buf);
}

function derNull() {
  return Buffer.from([0x05, 0x00]);
}

function derOid(oidStr) {
  const parts = oidStr.split('.').map(Number);
  const out = [parts[0] * 40 + parts[1]];
  for (let i = 2; i < parts.length; i++) {
    let v = parts[i];
    if (v === 0) {
      out.push(0);
      continue;
    }
    const enc = [];
    while (v > 0) {
      enc.unshift((v & 0x7f) | (enc.length > 0 ? 0x80 : 0));
      v >>= 7;
    }
    out.push(...enc);
  }
  return derTag(0x06, Buffer.from(out));
}

function derUtf8(str) {
  return derTag(0x0c, Buffer.from(str, 'utf8'));
}

function derUtcTime(date) {
  const yy = String(date.getUTCFullYear() % 100).padStart(2, '0');
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  const hh = String(date.getUTCHours()).padStart(2, '0');
  const mi = String(date.getUTCMinutes()).padStart(2, '0');
  const ss = String(date.getUTCSeconds()).padStart(2, '0');
  return derTag(0x17, Buffer.from(`${yy}${mm}${dd}${hh}${mi}${ss}Z`, 'ascii'));
}

function derExplicit(tagNum, inner) {
  return derTag(0xa0 | tagNum, inner);
}

function buildExtension(oidStr, critical, valueBuffer) {
  const items = [derOid(oidStr)];
  if (critical) {
    items.push(derTag(0x01, Buffer.from([0xff])));
  }
  items.push(derOctetString(valueBuffer));
  return derSeq(items);
}

function wrapPem(label, derBuffer) {
  const b64 = derBuffer.toString('base64');
  const lines = b64.match(/.{1,64}/g) || [];
  return `-----BEGIN ${label}-----\n${lines.join('\n')}\n-----END ${label}-----\n`;
}

function getLanIPv4Addresses() {
  const nets = os.networkInterfaces();
  const ips = new Set();
  for (const name of Object.keys(nets)) {
    const entries = nets[name] || [];
    for (const info of entries) {
      if (
        info &&
        info.family === 'IPv4' &&
        !info.internal &&
        !info.address.startsWith('169.254.')
      ) {
        ips.add(info.address);
      }
    }
  }
  return Array.from(ips).sort();
}

function generateSelfSignedCertPem(lanIps) {
  const { privateKey, publicKey } = crypto.generateKeyPairSync('rsa', {
    modulusLength: 2048,
  });

  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const keyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });

  const serialBytes = crypto.randomBytes(16);
  serialBytes[0] &= 0x7f;
  serialBytes[0] |= 0x01;

  const sha256RsaAlgId = derSeq([derOid('1.2.840.113549.1.1.11'), derNull()]);
  const commonName = derSeq([
    derSet([derSeq([derOid('2.5.4.3'), derUtf8('SinavMatik Local Mobile HTTPS')])]),
  ]);

  const now = Date.now();
  const notBefore = new Date(now - 24 * 60 * 60 * 1000);
  const notAfter = new Date(now + 365 * 24 * 60 * 60 * 1000);
  const validity = derSeq([derUtcTime(notBefore), derUtcTime(notAfter)]);

  // SAN girdileri: localhost + 127.0.0.1 + tüm aktif LAN IPv4 adresleri
  const sanEntries = [derTag(0x82, Buffer.from('localhost', 'ascii'))];
  const allIps = ['127.0.0.1', ...lanIps];
  for (const ip of allIps) {
    const octets = ip.split('.').map(Number);
    if (octets.length === 4 && octets.every((n) => Number.isInteger(n) && n >= 0 && n <= 255)) {
      sanEntries.push(derTag(0x87, Buffer.from(octets)));
    }
  }

  const extensions = derSeq([
    // basicConstraints: CA=FALSE
    buildExtension('2.5.29.19', true, derSeq([])),
    // keyUsage: digitalSignature + keyEncipherment
    buildExtension('2.5.29.15', true, derTag(0x03, Buffer.from([0x05, 0xa0]))),
    // extKeyUsage: id-kp-serverAuth
    buildExtension('2.5.29.37', false, derSeq([derOid('1.3.6.1.5.5.7.3.1')])),
    // subjectAltName
    buildExtension('2.5.29.17', false, derSeq(sanEntries)),
  ]);

  const tbs = derSeq([
    derExplicit(0, derInt(2)), // v3
    derInt(serialBytes),
    sha256RsaAlgId,
    commonName,
    validity,
    commonName,
    spkiDer,
    derExplicit(3, extensions),
  ]);

  const signature = crypto.sign('RSA-SHA256', tbs, privateKey);
  const certDer = derSeq([tbs, sha256RsaAlgId, derBitString(signature)]);
  const certPem = wrapPem('CERTIFICATE', certDer);

  // Node yerleşik X509Certificate doğrulaması
  new crypto.X509Certificate(certPem);

  return { certPem, keyPem, allIps };
}

function ensureDevCert(lanIps) {
  fs.mkdirSync(CERT_DIR, { recursive: true });
  const targetKey = JSON.stringify(['127.0.0.1', ...lanIps]);

  if (fs.existsSync(CERT_PATH) && fs.existsSync(KEY_PATH) && fs.existsSync(META_PATH)) {
    try {
      const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8'));
      const certPem = fs.readFileSync(CERT_PATH, 'utf8');
      const keyPem = fs.readFileSync(KEY_PATH, 'utf8');
      const x509 = new crypto.X509Certificate(certPem);
      const msLeft = new Date(x509.validTo).getTime() - Date.now();
      if (meta.sanKey === targetKey && msLeft > 30 * 24 * 60 * 60 * 1000) {
        return { certPem, keyPem };
      }
    } catch {
      // Yeniden üret
    }
  }

  const { certPem, keyPem } = generateSelfSignedCertPem(lanIps);
  fs.writeFileSync(CERT_PATH, certPem, 'utf8');
  fs.writeFileSync(KEY_PATH, keyPem, 'utf8');
  fs.writeFileSync(META_PATH, JSON.stringify({ sanKey: targetKey, createdAt: new Date().toISOString() }), 'utf8');
  return { certPem, keyPem };
}

function startProxy() {
  const lanIps = getLanIPv4Addresses();
  const { certPem, keyPem } = ensureDevCert(lanIps);

  const server = https.createServer({ key: keyPem, cert: certPem }, (req, res) => {
    const vitePort = resolveActiveVitePort();
    const proxyHeaders = {
      ...req.headers,
      'x-forwarded-proto': 'https',
      'x-forwarded-host': req.headers.host || `127.0.0.1:${HTTPS_PORT}`,
    };

    const proxyReq = http.request(
      {
        hostname: '127.0.0.1',
        port: vitePort,
        path: req.url || '/',
        method: req.method,
        headers: proxyHeaders,
      },
      (proxyRes) => {
        res.writeHead(proxyRes.statusCode || 200, proxyRes.headers);
        proxyRes.pipe(res, { end: true });
      }
    );

    proxyReq.on('error', () => {
      if (!res.headersSent) {
        res.writeHead(503, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(
          '<!doctype html><html><body style="font-family:sans-serif;padding:24px;"><h2>Vite geliştirme sunucusu hazırlanıyor...</h2><p>Lütfen 2 saniye sonra sayfayı yenileyin.</p></body></html>'
        );
      }
    });

    req.pipe(proxyReq, { end: true });
  });

  // WebSocket / Vite HMR tüneli
  server.on('upgrade', (req, socket, head) => {
    const vitePort = resolveActiveVitePort();
    const upstream = net.connect(vitePort, '127.0.0.1', () => {
      let rawReq = `${req.method} ${req.url} HTTP/${req.httpVersion}\r\n`;
      for (let i = 0; i < req.rawHeaders.length; i += 2) {
        rawReq += `${req.rawHeaders[i]}: ${req.rawHeaders[i + 1]}\r\n`;
      }
      rawReq += '\r\n';
      upstream.write(rawReq);
      if (head && head.length > 0) upstream.write(head);
      socket.pipe(upstream);
      upstream.pipe(socket);
    });
    upstream.on('error', () => socket.destroy());
    socket.on('error', () => upstream.destroy());
  });

  const cleanupPortMarker = () => {
    try {
      if (fs.existsSync(ACTIVE_HTTPS_PORT_PATH)) {
        fs.unlinkSync(ACTIVE_HTTPS_PORT_PATH);
      }
    } catch {
      // Yoksay
    }
  };
  process.on('exit', cleanupPortMarker);
  process.on('SIGINT', () => {
    cleanupPortMarker();
    process.exit(0);
  });
  process.on('SIGTERM', () => {
    cleanupPortMarker();
    process.exit(0);
  });

  server.listen(HTTPS_PORT, '0.0.0.0', () => {
    try {
      fs.writeFileSync(ACTIVE_HTTPS_PORT_PATH, String(HTTPS_PORT), 'utf8');
    } catch {
      // Yoksay
    }
    console.log('');
    console.log('===============================================================');
    console.log(' [Mobil Canlı Kamera HTTPS Köprüsü Hazır]');
    console.log(`  Yerel PC : https://localhost:${HTTPS_PORT}`);
    if (lanIps.length > 0) {
      for (const ip of lanIps) {
        console.log(`  Telefon  : https://${ip}:${HTTPS_PORT}  <-- Mobilde bunu açın!`);
      }
    }
    console.log('  Not: Telefonda http://<IP>:5173 açsanız bile otomatik olarak');
    console.log(`       https://<IP>:${HTTPS_PORT} adresine yönlendirilirsiniz.`);
    console.log('       İlk açılışta "Gelişmiş -> Devam Et" diyerek sertifikayı 1 kez onaylayın.');
    console.log('===============================================================');
    console.log('');
  });
}

startProxy();
