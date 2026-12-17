import { expect, mock, test } from 'claude-code/testing'

const PANE = {
  plugin: 'omnimic',
  component: 'Pane',
  requestId: 'omnimic-live',
  props: { title: 'OmniMic live view', isFocused: false, bodyColumns: 70, placement: 'dock', scroll: { offset: 0, bodyRows: 50 }, view: {} },
} as const

const step = (id: string, label: string, n: number) => ({ id, label, text: `about ${label}`, file: `${n}.png`, thumb: `${n + 1}.png`, width: 560, height: 560 })
const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
const FILE = '/tmp/omnimic-live-abc/live.json'
const LIVE = {
  version: 3, busy: null, title: 'Lens check 2', note: '', simulated: true, page: 'http://127.0.0.1:8765',
  panels: [{ file: '1.png', width: 400, height: 430 }], numbers: [['Flat area', '10.2 mrad of 30']], knobs: [['defocus (nm)', '-3.9']],
  history: [{ remaining: 0.65, flat_mrad: 2.4 }, { remaining: 0.07, flat_mrad: 10.2 }], log: [],
  active: null, shown: 0, image: null, scope: null,
}

test('the pane waits, then shows the picture and numbers of the last tool call', async ($, on) => {
  const clock = mock.clock(on)
  const opened: string[] = []
  on('command.register', () => ({ value: { command: 'omnimic-live' } }))
  on('ui.open', (_, e) => {
    opened.push(e.id)
    return { value: { isPlaced: true } }
  })
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('fs.read', (_, e) => ({ value: e.as === 'bytes' ? { base64: PNG } : JSON.stringify(LIVE) }) as never)
  on('tool.call', () => ({ result: { text: JSON.stringify({ live_view: { state: FILE } }) } }) as never)

  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const waiting = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect((await waiting.find({ type: 'Text', text: /Waiting/ }))?.text).toBe('Waiting for the first OmniMic tool call.')
  await waiting.unmount()

  await $.tool.call({ tool: 'Bash', command: 'ls' } as never)
  expect(opened.length).toBe(0)
  await $.tool.call({ tool: 'mcp__plugin_omnimic_omnimic__microscope_read_lens' } as never)
  expect(opened[0]).toBe('omnimic-live')
  await clock.advance(600)

  for (const surface of ['terminal', 'vscode'] as const) {
    const ui = await $.ui.mount({ ...PANE, surface })
    expect((await ui.find({ type: 'Text', text: /Lens check 2/ }))?.text).toBe('Lens check 2  (simulated)')
    expect(await ui.find({ type: 'Image' })).toBeTruthy()
    expect(await ui.find({ type: 'Text', text: /check 2 {2}0\.07/ })).toBeTruthy()
    await ui.unmount()
  }
})

/** A desktop session in the demo folder; `show` is what the server reports next, `asked` what the buttons wrote into the chat. */
async function desktop($: any, on: any, hasDemo = true) {
  const clock = mock.clock(on)
  const asked: { text: string; origin?: { asUser?: boolean } }[] = []
  let state: unknown = { ...LIVE, version: 1 }
  on('command.register', () => ({ value: { command: 'omnimic-live' } }))
  on('ui.open', () => ({ value: { isPlaced: true } }))
  on('session.start', (_: unknown, e: any) => ({ cwd: e.cwd }))
  on('turn.complete', (_: unknown, e: any) => ({ text: e.answer }))
  on('prompt.submit', (_: unknown, e: any) => {
    asked.push(e)
    return { text: e.text }
  })
  on('fs.list', (_: unknown, e: any) => ({
    value: hasDemo && String(e.path).endsWith('/demo/images') ? [{ name: 'crystal_blurred_noisy.png', kind: 'file', size: 1, mtimeMs: 0, isLink: false }] : [],
  }))
  on('fs.read', (_: unknown, e: any) => ({ value: e.as === 'bytes' ? { base64: PNG } : JSON.stringify(state) }))
  on('tool.call', () => ({ result: { text: JSON.stringify({ live_view: { state: FILE } }) } }))
  await $.session.start({ cwd: '/repo', surface: 'desktop', isInteractive: true })
  const show = async (next: object) => {
    state = { ...LIVE, ...next }
    await $.tool.call({ tool: 'mcp__plugin_omnimic_omnimic__find_defects' })
    await clock.advance(600)
  }
  return { asked, show, mount: () => $.ui.mount({ ...PANE, surface: 'desktop' }) }
}

const IMAGE = {
  steps: [step('original', 'Original', 10), step('defects', 'Defects', 12), step('filled', 'Filled', 14), step('clean', 'Clean', 16)],
  show: 'clean', name: 'wse2.png', path: '/repo/demo/images/wse2.png', simulated: false, estimates: false, numbers: [['Defects hidden', '178']],
}
const SCOPE = {
  steps: [step('before', 'Before', 20), step('after', 'After', 22)],
  show: 'after', name: 'Graphene, seed 3', path: '', simulated: true, estimates: false, numbers: [], aligned: true,
}

test('desktop: the empty window offers the demo image and the microscope', async ($, on) => {
  const { asked, mount } = await desktop($, on)
  const ui = await mount()
  expect(await ui.find({ type: 'Text', text: /Open a microscope image/ })).toBeTruthy()
  await ui.press({ key: 'demo' })
  expect(asked[0]?.text).toBe('Describe the image "/repo/demo/images/crystal_blurred_noisy.png" with OmniMic.')
  // the buttons step aside until Claude has answered
  expect(await ui.find({ key: 'demo' })).toBeUndefined()
  await $.turn.complete({ answer: 'Done.' } as never)
  expect(await ui.find({ key: 'do-Start microscope' })).toBeTruthy()
  await ui.unmount()
})

test('desktop: without the demo folder there is no demo button', async ($, on) => {
  const { mount } = await desktop($, on, false)
  const ui = await mount()
  expect(await ui.find({ key: 'demo' })).toBeUndefined()
  expect(await ui.find({ key: 'do-Start microscope' })).toBeTruthy()
  await ui.unmount()
})

test('desktop: steps switch the large picture, a new result brings its own step back', async ($, on) => {
  const { show, mount } = await desktop($, on)
  await show({ version: 5, active: 'image', shown: 1, image: IMAGE })
  const ui = await mount()
  expect(await ui.find({ type: 'Text', text: /about Clean/ })).toBeTruthy()
  await ui.press({ key: 'step-defects' })
  expect(await ui.find({ type: 'Text', text: /about Defects/ })).toBeTruthy()
  expect(await ui.find({ type: 'Text', text: /about Clean/ })).toBeUndefined()
  expect(await ui.find({ type: 'Text', text: /simulated/ })).toBeUndefined()
  await show({ version: 6, active: 'image', shown: 2, image: { ...IMAGE, show: 'filled' } })
  expect(await ui.find({ type: 'Text', text: /about Filled/ })).toBeTruthy()
  await ui.unmount()
})

for (const [view, label, words] of [
  ['image', 'Clean', /Clean up the image "\/repo\/demo\/images\/wse2.png"/],
  ['image', 'Find defects', /Find the defects in the image "\/repo/],
  ['image', 'Restore', /Restore the image "\/repo/],
  ['image', 'Describe', /Describe the image "\/repo/],
  ['scope', 'Correct', /adjust until it is aligned/],
  ['scope', 'Read lens', /Do not correct/],
  ['scope', 'Take image', /Take an image with the simulated microscope/],
] as const) {
  test(`desktop: ${label} asks Claude, once`, async ($, on) => {
    const { asked, show, mount } = await desktop($, on)
    await show({ version: 5, active: view, shown: 1, image: IMAGE, scope: SCOPE })
    const ui = await mount()
    await ui.press({ key: `do-${label}` })
    expect(asked.length).toBe(1)
    expect(words.test(asked[0]!.text)).toBe(true)
    expect(await ui.find({ key: `do-${label}` })).toBeUndefined()
    await ui.unmount()
  })
}

test('desktop: the microscope says simulated and draws the lens error', async ($, on) => {
  const { show, mount } = await desktop($, on)
  await show({ version: 5, active: 'scope', shown: 1, image: IMAGE, scope: SCOPE })
  const ui = await mount()
  expect(await ui.find({ type: 'Text', text: /^simulated$/ })).toBeTruthy()
  expect(await ui.find({ type: 'Svg' })).toBeTruthy()
  expect(await ui.find({ type: 'Text', text: /flat area 10\.2 of 30 mrad/ })).toBeTruthy()
  await ui.press({ key: 'tab-image' })
  expect(await ui.find({ type: 'Svg' })).toBeUndefined()
  expect(await ui.find({ key: 'do-Clean' })).toBeTruthy()
  await ui.unmount()
})

test('desktop: press a part of the picture to crop, and go back to the whole image', async ($, on) => {
  const { asked, show, mount } = await desktop($, on)
  const tiles = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(i => ({ file: `${30 + i}.png`, x: (i % 3) * 341, y: Math.floor(i / 3) * 341, width: 341, height: 341 }))
  const whole = { ...IMAGE, tiles }
  await show({ version: 5, active: 'image', shown: 1, image: whole })
  const ui = await mount()
  expect(await ui.find({ key: 'crop-0' })).toBeUndefined()
  await ui.press({ key: 'crop' })
  await ui.press({ key: 'crop-5' })
  expect(asked[0]?.text).toBe('Crop the image "/repo/demo/images/wse2.png" with OmniMic to its right part: x 682, y 341, width 341, height 341 px.')
  await $.turn.complete({ answer: 'Done.' } as never)

  const crop = { ...IMAGE, steps: [step('whole', 'Overview', 50), step('original', 'Crop', 52)], show: 'original', name: 'wse2_crop.tif', path: '/r/wse2_crop.tif', tiles: [], whole }
  await show({ version: 6, active: 'image', shown: 2, image: crop })
  expect(await ui.find({ key: 'crop-0' })).toBeUndefined()
  expect(await ui.find({ type: 'Text', text: /wse2_crop/ })).toBeTruthy()
  expect(await ui.find({ key: 'crop' })).toBeUndefined() // too small for another crop
  await ui.press({ key: 'whole' })
  await ui.press({ key: 'do-Restore' })
  expect(/wse2\.png/.test(asked[1]!.text)).toBe(true)
  await ui.unmount()
})

test('desktop: a crystal has a 3D button; the structure has views and turns', async ($, on) => {
  const { asked, show, mount } = await desktop($, on)
  const ui = await mount()
  await show({ version: 2, active: 'image', shown: 1, image: IMAGE })
  expect(await ui.find({ key: 'do-3D' })).toBeUndefined()
  await show({ version: 3, active: 'image', shown: 2, image: { ...IMAGE, crystal: true } })
  await ui.press({ key: 'do-3D' })
  expect(asked[0]?.text).toContain('in 3D with OmniMic. If the material is not clear from our chat, ask me first.')
  await $.turn.complete({ answer: 'Done.' } as never)

  const tilts = Array.from({ length: 12 }, (_, i) => step(`tilt${i}`, `tilt${i}`, 40 + 2 * i))
  const model = { ...IMAGE, steps: [step('top', 'top', 30), step('side', 'side', 32), ...tilts], show: 'tilt0', numbers: [['Atoms', '737']], doubt: 'Looks unlike WSe2.', spot: '236 px wide part of wse2.png' }
  await show({ version: 4, active: 'model', shown: 3, image: IMAGE, model })
  const seen = async (text: string) => expect(await ui.find({ type: 'Text', text: new RegExp(`about ${text}$`) })).toBeTruthy()
  await seen('tilt0')
  expect(await ui.find({ type: 'Text', text: /Looks unlike WSe2/ })).toBeTruthy()
  await ui.press({ key: 'turn-left' })
  await seen('tilt11')
  await ui.press({ key: 'turn-right' })
  await ui.press({ key: 'turn-right' })
  await seen('tilt1')
  await ui.press({ key: 'view-side' })
  await seen('side')
  expect(await ui.find({ key: 'turn-left' })).toBeUndefined()
  await ui.press({ key: 'view-top' })
  await seen('top')
  await ui.unmount()
})
