// Renders film.html frame by frame.
// Usage: node render.js <framesDir> <outDir> [t1,t2,...]
//   framesDir: site recordings extracted as <name>-desk/0001.jpg and <name>-mob/0001.jpg
//   With a time list, renders only those stills (for checking); otherwise all frames at 30 fps.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
const [framesDir, outDir, only] = process.argv.slice(2);
const FPS = 30, DUR = 47;
(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1080, height: 1350 } });
  await p.addInitScript(f => { window.FRAMES = f; }, 'file://' + path.resolve(framesDir));
  await p.goto('file://' + path.join(__dirname, 'film.html'));
  await p.evaluate(() => document.fonts.ready);
  await p.waitForLoadState('networkidle');
  const times = only ? only.split(',').map(Number) : [...Array(FPS * DUR).keys()].map(i => i / FPS);
  for (let i = 0; i < times.length; i++) {
    await p.evaluate(t => window.render(t), times[i]);
    const name = only ? `still-${times[i]}.jpg` : `f${String(i).padStart(5, '0')}.jpg`;
    await p.screenshot({ path: path.join(outDir, name), type: 'jpeg', quality: 94 });
  }
  await b.close();
})();
