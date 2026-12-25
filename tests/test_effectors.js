// Run: node tests/test_effectors.js
// The end effector controls and the pick sequence of frontend/tab.js, against a mock
// ExtensionAPI: no StudioX, no server, no robot. jsdom comes from the StudioX `blockly`
// checkout beside this repository (STUDIOX_ROOT overrides where that is).
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');

const root = path.resolve(__dirname, '..');
const studiox = process.env.STUDIOX_ROOT || path.resolve(root, '../blockly');
const { JSDOM } = createRequire(path.join(studiox, 'package.json'))('jsdom');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');

const GRIPPER = ['open', 'close', 'off'];
const ARMS = {
  COM7: [   // Miromax
    { id: 'two_finger_soft_gripper', name: '2-Finger Soft Gripper', actions: GRIPPER, sendsCommand: true },
    { id: 'soft_beak_gripper', name: 'Soft-Beak Gripper', actions: GRIPPER, sendsCommand: true },
    { id: 'single_suction_cup', name: 'Suction Cup', actions: ['suction', 'off'], sendsCommand: true }
  ],
  COM3: [   // Mirobot
    { id: 'suction', name: 'Suction Cup', actions: ['suction', 'blow', 'off'], sendsCommand: true },
    { id: 'gripper', name: 'Gripper', actions: GRIPPER, sendsCommand: true }
  ],
  COM9: [   // Haro380
    { id: 'soft_beak_gripper', name: 'Soft-Beak Gripper', actions: GRIPPER, sendsCommand: false }
  ]
};
const OBJECT = { x: 100, y: 10, z: 20 }, DROP = { x: 200, y: 0, z: 30 };

/** Open the tab. `api` replaces parts of the mock; undefined takes one away. */
async function openTab({ data = {}, api = {}, objects = 1 } = {}) {
  const win = new JSDOM('<body>' + read('frontend/tab.html') + '</body>', { runScripts: 'outside-only' }).window;
  const wait = win.setTimeout.bind(win);
  win.setTimeout = (fn, ms) => wait(fn, Math.min(ms || 0, 2));
  const tab = { win, log: [], notes: [], onAction: null, objects, activate: [] };
  const store = Object.assign({
    'selectedPort': 'COM7', dropPosition: DROP, pickSettings: null
  }, data);
  tab.store = store;
  const place = { '100,10,30': 'above object', '100,10,20': 'at object', '200,0,40': 'above drop', '200,0,30': 'at drop' };

  win.fetch = async (url, options) => {
    const route = url.replace('http://mock', ''), body = JSON.parse(options.body);
    assert.strictEqual(route, '/cmd/jog', 'the tab sends the arm nothing but moves itself');
    tab.log.push(place[[body.values.x, body.values.y, body.values.z].join()]);
    return { json: async () => ({ success: true }) };
  };
  win.ExtensionAPI = Object.assign({
    getServerUrl: () => 'http://mock',
    getData: (name, key) => store[key] || null,
    setData: (name, key, value) => { store[key] = JSON.parse(JSON.stringify(value)); },
    onActivate: (name, fn) => tab.activate.push(fn),
    onDeactivate() {},
    showNotification: (text, kind) => tab.notes.push([kind, text]),
    getDevices: async () => ({
      success: true, ports: Object.keys(ARMS).map(port => ({ port, model: port, connected: true }))
    }),
    pickDefaultPort: ports => ports[0].port,
    getRobotStatus: async () => ({ success: true, state: 'Idle', coordinates: { X: 0, Y: 0, Z: 0 } }),
    fetch: async (name, route) => {
      if (route === '/calibration') return { success: true, calibration: {} };
      if (route === '/detections') {
        const left = tab.objects;
        if (tab.takeOne) tab.objects -= 1;
        return { success: true, detections: Array.from({ length: left }, () => ({ name: 'red', center_px: [1, 1] })) };
      }
      if (route === '/pick-position') return { success: true, position: OBJECT };
      return { success: false };
    },
    getEffectors: async port => ARMS[port] || [],
    setEffector: async (port, type, action) => {
      const tool = (ARMS[port] || []).find(item => item.id === type);
      assert.ok(tool && tool.actions.includes(action), `${port} ${type} takes ${action}`);
      const reply = tab.onAction && await tab.onAction(action);
      if (reply) return reply;
      tab.log.push(action);
      return { success: true, sent: tool.sendsCommand };
    }
  }, api);
  Object.keys(api).forEach(key => { if (api[key] === undefined) delete win.ExtensionAPI[key]; });

  win.eval(read('frontend/tab.js'));
  tab.$ = id => win.document.getElementById('cvpick-' + id);
  tab.settle = () => new Promise(resolve => setTimeout(resolve, 15));
  tab.choose = async (id, value) => {
    tab.$(id).value = value;
    tab.$(id).dispatchEvent(new win.Event('change'));
    await tab.settle();
  };
  tab.buttons = () => [...tab.$('effector-actions').children].map(btn => btn.textContent);
  tab.press = async label => {
    [...tab.$('effector-actions').children].find(btn => btn.textContent === label).click();
    await tab.settle();
  };
  tab.pick = async () => {
    tab.log.length = tab.notes.length = 0;
    tab.$('pick-all').click();
    await tab.settle();
    for (let i = 0; i < 200 && !tab.$('pick-stop').disabled; i++) await tab.settle();
    assert.ok(tab.$('pick-stop').disabled && !tab.$('pick-all').disabled, 'the pick is over and can be started again');
    return tab.log.slice();
  };
  await tab.settle();
  return tab;
}

const DROP_OFF = release => ['above object', 'above drop', 'at drop', release, 'above drop'];

async function main() {
  // ── The tools and buttons are the arm's own ──
  let tab = await openTab();
  const options = () => [...tab.$('effector-select').options].slice(1).map(option => option.textContent);
  assert.deepStrictEqual(options(), ['2-Finger Soft Gripper', 'Soft-Beak Gripper', 'Suction Cup']);
  assert.deepStrictEqual([tab.$('effector-select').value, tab.buttons()], ['', []], 'no tool is assumed');
  assert.deepStrictEqual(await tab.pick(), [], 'and nothing moves without one');
  assert.deepStrictEqual(tab.notes, [['error', 'Select an end effector first']]);

  await tab.choose('effector-select', 'soft_beak_gripper');
  assert.deepStrictEqual(tab.buttons(), ['Open', 'Close', 'Off']);
  await tab.press('Open');
  assert.deepStrictEqual(tab.log.splice(0), ['open'], 'the action is sent as what it means, not reversed');
  assert.strictEqual(tab.$('effector-actions').querySelector('.active').textContent, 'Open');
  await tab.choose('effector-select', 'single_suction_cup');
  assert.deepStrictEqual(tab.buttons(), ['Suction', 'Off'], 'no blow on a Miromax');

  await tab.choose('robot-select', 'COM3');
  assert.deepStrictEqual([options(), tab.$('effector-select').value], [['Suction Cup', 'Gripper'], '']);
  await tab.choose('effector-select', 'suction');
  assert.deepStrictEqual(tab.buttons(), ['Suction', 'Blow', 'Off']);
  await tab.choose('robot-select', 'COM7');
  assert.strictEqual(tab.$('effector-select').value, 'single_suction_cup', 'each arm keeps its tool');
  await tab.choose('robot-select', 'COM9');
  await tab.choose('effector-select', 'soft_beak_gripper');
  assert.match(tab.$('effector-note').textContent, /World only/);

  // ── Pick order: grippers open first, suction cups go first, and either can be switched ──
  tab = await openTab({ objects: 2 });
  await tab.choose('effector-select', 'soft_beak_gripper');
  assert.ok(tab.$('order-open-first').classList.contains('active'));
  const openGo = ['above object', 'open', 'at object', 'close', ...DROP_OFF('open')];
  assert.deepStrictEqual(await tab.pick(), [...openGo, ...openGo, 'off']);
  tab.$('order-go-first').click();
  const goOpen = ['above object', 'close', 'at object', 'open', 'close', ...DROP_OFF('open')];
  assert.deepStrictEqual(await tab.pick(), [...goOpen, ...goOpen, 'off'], 'it goes down closed, also after a drop');

  tab.objects = 1;
  await tab.choose('effector-select', 'single_suction_cup');
  assert.ok(tab.$('order-go-first').classList.contains('active'));
  assert.strictEqual(tab.$('order-go-first').textContent, 'Go, then suction');
  assert.deepStrictEqual(await tab.pick(), ['above object', 'at object', 'suction', ...DROP_OFF('off'), 'off']);
  tab.$('order-open-first').click();
  assert.deepStrictEqual(await tab.pick(), ['above object', 'suction', 'at object', ...DROP_OFF('off'), 'off']);

  // ── Tool and order are remembered ──
  tab = await openTab({ data: { pickSettings: tab.store.pickSettings } });
  assert.strictEqual(tab.$('effector-select').value, 'single_suction_cup');
  assert.ok(tab.$('order-open-first').classList.contains('active'));
  await tab.choose('effector-select', 'soft_beak_gripper');
  assert.ok(tab.$('order-go-first').classList.contains('active'), 'each tool keeps its order');

  // ── Scan "Each pick" takes the same path ──
  tab = await openTab({ objects: 2 });
  await tab.choose('effector-select', 'soft_beak_gripper');
  tab.$('scan-each').click();
  tab.takeOne = true;
  assert.deepStrictEqual(await tab.pick(), [...openGo, ...openGo, 'off']);
  assert.match(tab.$('pick-progress').textContent, /Done! 2 objects/);

  // ── A tool that did not act ends the pick: the arm does not go on without it ──
  tab = await openTab({ objects: 2 });
  await tab.choose('effector-select', 'soft_beak_gripper');
  tab.onAction = action => action === 'close' && { success: false, error: 'x', code: 'homing' };
  assert.deepStrictEqual(await tab.pick(), ['above object', 'open', 'at object', 'off']);
  assert.match(tab.$('pick-progress').textContent, /Stopped \(0\/2 picked\): The robotic arm is homing/);
  tab.onAction = () => { throw new Error('Failed to fetch'); };
  assert.deepStrictEqual(await tab.pick(), ['above object']);
  assert.deepStrictEqual(tab.notes, [['error', 'Pick stopped: Cannot reach the StudioX server']], 'said once');
  tab.notes.length = 0;
  await tab.press('Open');
  assert.deepStrictEqual(tab.notes, [['error', 'Cannot reach the StudioX server']]);
  assert.strictEqual(tab.$('effector-actions').querySelector('.active'), null, 'not shown as open');

  // ── Stop: off once, and last. The arm and tool stay as they are while a pick runs ──
  tab = await openTab({ objects: 2 });
  await tab.choose('effector-select', 'soft_beak_gripper');
  tab.onAction = action => {
    if (action !== 'close') return;
    for (const id of ['robot-select', 'effector-select', 'order-go-first']) assert.ok(tab.$(id).disabled, id);
    setImmediate(() => tab.$('pick-stop').click());
  };
  assert.deepStrictEqual(await tab.pick(), ['above object', 'open', 'at object', 'close', 'off']);
  assert.match(tab.$('pick-progress').textContent, /^Stopped \(0\/2 picked\)$/);

  // ── A StudioX without the API, and an arm it does not know yet ──
  tab = await openTab({ api: { getEffectors: undefined, setEffector: undefined } });
  assert.match(tab.$('effector-note').textContent, /Update StudioX/);
  assert.deepStrictEqual(await tab.pick(), []);
  assert.deepStrictEqual(tab.notes, [['error', 'Update StudioX to control the end effector']]);

  let known = false;
  tab = await openTab({ api: { getEffectors: async port => known ? ARMS[port] : [] } });
  assert.match(tab.$('effector-note').textContent, /No end effectors found/);
  known = true;
  tab.activate.forEach(fn => fn());
  await tab.settle();
  assert.strictEqual(options().length, 3, 'asked again when the tab is opened');
  assert.ok(tab.$('effector-note').hidden);

  console.log('effectors: tools per arm, actions, pick orders, refusals, stop, missing API ok');
  process.exit(0);
}

main().catch(error => { console.error(error); process.exit(1); });
