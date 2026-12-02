// Renders carousel.html into slide PNGs and a PDF for LinkedIn's document post.
// Run from this folder: node render.js
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1080, height: 1350 }, deviceScaleFactor: 2 });
  await p.goto('file://' + path.join(__dirname, 'carousel.html'));
  await p.waitForLoadState('networkidle');
  const slides = await p.$$('section');
  for (let i = 0; i < slides.length; i++) {
    await slides[i].screenshot({ path: path.join(__dirname, `slide-${i + 1}.png`) });
  }
  await p.pdf({ path: path.join(__dirname, 'carousel.pdf'), width: '1080px', height: '1350px', printBackground: true });
  await b.close();
})();
