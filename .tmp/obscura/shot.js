// Снимок страницы через CDP-сервер Obscura (браузерная сессия).
// Использование: node shot.js <url> <out.png> [width] [height] [fullPage]
const fs = require('fs');

const url = process.argv[2];
const out = process.argv[3];
const width = Number(process.argv[4] || 1440);
const height = Number(process.argv[5] || 900);
const fullPage = process.argv[6] === 'full';

async function main() {
  const version = await (await fetch('http://127.0.0.1:9222/json/version')).json();
  const ws = new WebSocket(version.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();

  ws.addEventListener('message', (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    }
  });

  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
  });

  function send(method, params = {}, sessionId) {
    return new Promise((resolve, reject) => {
      const msgId = ++id;
      pending.set(msgId, { resolve, reject });
      const payload = { id: msgId, method, params };
      if (sessionId) payload.sessionId = sessionId;
      ws.send(JSON.stringify(payload));
    });
  }

  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });

  await send('Page.enable', {}, sessionId);
  await send('Emulation.setDeviceMetricsOverride', {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: false,
  }, sessionId);
  await send('Page.navigate', { url }, sessionId);
  await new Promise((resolve) => setTimeout(resolve, 5000));
  await send('Runtime.evaluate', {
    expression: `(() => {
      document.querySelectorAll('button').forEach((b) => {
        if (/^(принять|accept|согласен|agree)$/i.test((b.textContent || '').trim())) b.click();
      });
      const marks = ['cookie', 'privacy', 'gdpr', 'consent'];
      document.querySelectorAll('div,section,aside').forEach((e) => {
        const key = ((e.id || '') + ' ' + (e.className || '')).toLowerCase();
        if (marks.some((m) => key.includes(m)) && getComputedStyle(e).position === 'fixed') {
          e.style.display = 'none';
        }
      });
    })()`,
  }, sessionId);
  await new Promise((resolve) => setTimeout(resolve, 500));

  const metrics = await send('Page.getLayoutMetrics', {}, sessionId);
  const contentSize = metrics.cssContentSize || metrics.contentSize;
  const params = { format: 'png', captureBeyondViewport: fullPage };
  if (fullPage) {
    const maxHeight = Math.min(contentSize.height, 12000);
    params.clip = { x: 0, y: 0, width: contentSize.width, height: maxHeight, scale: 1 };
  }

  const shot = await send('Page.captureScreenshot', params, sessionId);
  fs.writeFileSync(out, Buffer.from(shot.data, 'base64'));
  console.log(JSON.stringify({ out, width, height, contentHeight: contentSize.height }));
  await send('Target.closeTarget', { targetId });
  ws.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
