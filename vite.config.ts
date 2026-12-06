import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const CERT_DIR = path.join(__dirname, '.dev-certs');
const ACTIVE_VITE_PORT_PATH = path.join(CERT_DIR, 'active-vite-port.txt');
const ACTIVE_HTTPS_PORT_PATH = path.join(CERT_DIR, 'active-https-port.txt');

/**
 * Mobil Canlı Kamera HTTPS Köprüsü Eklentisi:
 * 1) Gerçek Vite portunu (5173 veya 5174) `.dev-certs/active-vite-port.txt` içine yazar.
 * 2) Telefondan/LAN IP'den güvensiz HTTP (ör. http://192.168.1.200:5173) açıldığında
 *    yerel HTTPS köprüsü (https://192.168.1.200:5443) aktifse otomatik 302 yönlendirme yapar.
 *    (Bilgisayardaki http://localhost:5173 erişimine dokunmaz.)
 */
function mobileHttpsBridgePlugin(): Plugin {
  return {
    name: 'sinavmatik-mobile-https-bridge',
    configureServer(server) {
      server.httpServer?.once('listening', () => {
        const addr = server.httpServer?.address();
        if (addr && typeof addr === 'object' && addr.port) {
          try {
            fs.mkdirSync(CERT_DIR, { recursive: true });
            fs.writeFileSync(ACTIVE_VITE_PORT_PATH, String(addr.port), 'utf8');
          } catch {
            // Yoksay
          }
        }
      });

      server.middlewares.use((req, res, next) => {
        const forwardedProto = String(req.headers['x-forwarded-proto'] || '').toLowerCase();
        const accept = String(req.headers.accept || '');
        const hostHeader = String(req.headers.host || '');
        const hostname = hostHeader.split(':')[0]?.toLowerCase() || '';

        const isLocalhost =
          hostname === 'localhost' ||
          hostname === '127.0.0.1' ||
          hostname === '::1' ||
          hostname === '';

        if (
          req.method === 'GET' &&
          !isLocalhost &&
          forwardedProto !== 'https' &&
          accept.includes('text/html') &&
          fs.existsSync(ACTIVE_HTTPS_PORT_PATH)
        ) {
          try {
            const httpsPort = fs.readFileSync(ACTIVE_HTTPS_PORT_PATH, 'utf8').trim() || '5443';
            const targetUrl = `https://${hostname}:${httpsPort}${req.url || '/'}`;
            res.statusCode = 302;
            res.setHeader('Location', targetUrl);
            res.end();
            return;
          } catch {
            // Yönlendirme başarısız olursa normal HTTP devam etsin
          }
        }
        next();
      });
    },
  };
}

const rawBasePath = (process.env.VITE_BASE_PATH || '/').trim().replace(/\/+$/, '');
const viteBasePath = rawBasePath ? `${rawBasePath}/` : '/';

export default defineConfig({
  base: viteBasePath,
  plugins: [react(), tailwindcss(), mobileHttpsBridgePlugin()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:3001',
        changeOrigin: true,
      },
    },
  },
});
