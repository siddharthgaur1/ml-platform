// Renders index.html to demo.mp4 and demo.gif, frame by frame. Needs playwright and ffmpeg.
//   node docs/demo/render.js
const { chromium } = require('playwright');
const { spawn, execFileSync } = require('child_process');
const path = require('path');
const FPS = 24, here = f => path.join(__dirname, f);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1.5 });
  await page.goto('file://' + here('index.html'));
  await page.evaluate(() => document.fonts.ready);
  const seconds = await page.evaluate(() => window.DURATION);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', FPS, '-i', '-',
    '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', here('demo.mp4')],
    { stdio: ['pipe', 'inherit', 'inherit'] });
  for (let i = 0; i < seconds * FPS; i++) {
    await page.evaluate(t => window.seek(t), i / FPS);
    if (!ff.stdin.write(await page.screenshot({ type: 'jpeg', quality: 95 }))) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end();
  await new Promise(r => ff.on('close', r));
  await browser.close();
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', here('demo.mp4'), '-vf',
    'fps=10,scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
    here('demo.gif')]);
})();
