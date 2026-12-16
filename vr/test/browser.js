import { chromium } from 'playwright';
import assert from 'node:assert/strict';

const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL || 'chrome',
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const failures = [];
  page.on('pageerror', (err) => {
    console.error(err);
    failures.push(err.message);
  });
  page.on('console', (m) => {
    if (m.type() === 'error') {
      console.error(m.text());
      failures.push(m.text());
    }
  });
  await page.addInitScript({ path: 'test/xrmock.js' });
  await page.goto(new URL('../dist/index.html', import.meta.url).href);
  const el = (selector) => page.locator(selector);
  const level = () => el('#level').textContent();
  const shot = async (name) => {
    console.log(name);
    if (process.env.SHOTS) await page.screenshot({ path: process.env.SHOTS + '/' + name + '.png' });
  };
  const frames = async (n = 3) => {
    const start = await page.evaluate(() => __xr.frames);
    await page.waitForFunction((target) => __xr.frames >= target, start + n, { timeout: 60000 });
  };
  assert.equal(await level(), '26');
  await page.waitForTimeout(1000);
  await shot('galaxy');
  assert.equal(await el('[data-key="galaxy"]').getAttribute('aria-pressed'), 'true');
  await el('[data-key="galaxy"]').click();
  assert.equal(await el('#labels span').count(), 5);
  await page.waitForTimeout(1200);
  await shot('desktop');
  // Select an expert on a neighboring disc and return via history.
  const label = await el('#labels span').last().boundingBox();
  const center = 720;
  for (let x = center; x < center + 260; x += 5) {
    await page.mouse.move(x, label.y);
    if ((await el('#tip').isVisible()) && (await el('#tip').textContent()).startsWith('L28')) {
      await page.mouse.click(x, label.y);
      break;
    }
  }
  assert.equal(await level(), '28');
  await el('[data-key="back"]').click();
  assert.equal(await level(), '26');
  await el('[data-key="up"]').click();
  assert.equal(await level(), '27');
  await el('[data-key="down"]').click();
  await el('#samples button').nth(1).click();
  assert.equal(await el('#positions').innerText(), '242');
  await el('#peers button').first().click();
  await el('[data-key="back"]').click();
  assert.equal(await level(), '26');
  await el('#matches').click();
  await el('.match').first().click();
  await el('#samples button').first().click();
  await page.keyboard.press('g');
  assert.equal(await el('[data-key="galaxy"]').getAttribute('aria-pressed'), 'true');
  await el('#enter').click();
  await frames(4);
  await shot('stereo');
  const press = async (x, y) => {
    await page.evaluate(
      ([x, y]) => {
        __xr.state.override = { right: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, -0.35, 1] };
        __xr.button('right', 0, true);
      },
      [x, y],
    );
    await frames();
    await page.evaluate(() => __xr.button('right', 0, false));
    await frames();
  };
  await press(0, 1.898); // Watch galaxy
  await frames(15);
  await shot('watch');
  await press(-0.11, 0.85); // Pause spin
  await press(0.11, 0.85); // Show panels
  await press(-0.68, 1.314); // Switch to the neighboring layer stack
  await frames(12);
  await shot('stack');
  await page.evaluate(() => __xr.stick('right', 0, -1));
  await frames();
  assert.equal(await level(), '27');
  await page.evaluate(() => __xr.stick('right', 0, 0));
  await frames();
  // Right trigger aimed at the minus sign on the floating layer panel.
  await press(-0.246, 1.989);
  assert.equal(await level(), '26');
  const hand = async (side, x, y, closed) => {
    await page.evaluate(
      ({ side, x, y, closed }) => {
        const joints = { 'index-finger-tip': [x, y, -0.35], 'thumb-tip': [x, y - (closed ? 0.012 : 0.05), -0.35] };
        const src = __xr.session.inputSources.find((s) => s.handedness === side);
        if (!src.hand) __xr.track(side, joints);
        else for (const [name, pose] of Object.entries(joints)) src.hand.get(name).pose = pose;
        __xr.state.override[side] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, -0.35, 1];
      },
      { side, x, y, closed },
    );
    await frames(3);
  };
  await hand('right', 0.12, 1.4, false);
  await frames(10);
  await hand('right', 0.12, 1.4, true);
  await hand('right', 0.12, 1.5, true);
  await hand('right', 0.12, 1.5, false);
  assert.equal(await level(), '27');
  await hand('left', -0.12, 1.4, true);
  await hand('right', 0.12, 1.5, true);
  await hand('left', -0.21, 1.5, true);
  await hand('right', 0.21, 1.6, true);
  await shot('two-hands');
  await hand('left', -0.21, 1.5, false);
  await hand('right', 0.21, 1.6, false);
  assert.equal(await level(), '27');
  // Aim the left hand at English in the samples panel, then select the next token.
  for (const [x, y] of [
    [-0.62, 1.66],
    [0.314, 0.976],
  ]) {
    await hand('left', x, y, false);
    await frames(6);
    await hand('left', x, y, true);
    await hand('left', x, y, false);
  }
  await page.evaluate(() => __xr.session.end());
  assert.equal(await el('[data-key="galaxy"]').getAttribute('aria-pressed'), 'false');
  assert.equal(await el('#positions').innerText(), '295');
  assert.equal(await el('#index').innerText(), '2 / 295');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(500);
  await shot('mobile');
  const x = await el('#labels .active').evaluate((el) => el.getBoundingClientRect().x);
  assert.ok(x > 315 && x < 390, 'normal camera framing restored after XR');
  await el('[data-key="left"]').click();
  await el('#samples button').nth(3).click();
  assert.equal(await el('#positions').innerText(), '344');
  assert.deepEqual(failures, []);
  console.log('Desktop, stereo XR, controllers, tracked hands, exit and mobile passed');
} finally {
  await browser.close();
}
