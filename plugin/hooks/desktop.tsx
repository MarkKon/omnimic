// The window in the Code tab of the desktop app: one large picture, its steps, and buttons that ask Claude.
import { atom, read, update } from 'claude-code'
import type { EngineInterface, RenderInput } from 'claude-code'

import type { Live, Tab } from '../types'

const chosen = atom({ plugin: 'omnimic', key: 'chosen' } as const, {}, { shape: 'chosen-1' })
const asked = atom({ plugin: 'omnimic', key: 'asked' } as const, '', { shape: 'asked-1' })
const folder = atom({ plugin: 'omnimic', key: 'folder' } as const, { images: [], demo: '' }, { shape: 'folder-1' })

const PARTS = ['upper left', 'upper', 'upper right', 'left', 'central', 'right', 'lower left', 'lower', 'lower right']

type DesktopPane = Extract<RenderInput, { component: 'Pane' }> & { surface: 'desktop' }

const base = (path: string) => path.slice(path.lastIndexOf('/') + 1)

/** A new result brings its own step to the front. */
export async function showNewest($: EngineInterface) {
  await update($, chosen, () => ({}))
}

/** The buttons come back once Claude has answered. */
export async function endRequest($: EngineInterface) {
  if (await read($, asked)) await update($, asked, () => '')
}

/** Finds the images in the folder of the session, in its images/ and in demo/images/. */
export async function lookAround($: EngineInterface, cwd: string) {
  const images: string[] = []
  for (const dir of [cwd, `${cwd}/images`, `${cwd}/demo/images`]) {
    const entries = await $.fs.list(dir).catch(() => [])
    for (const f of entries) if (f.kind === 'file' && /\.(png|jpe?g|tiff?|bmp)$/i.test(f.name)) images.push(`${dir}/${f.name}`)
  }
  const demo = images.find(p => p.endsWith('images/crystal_blurred_noisy.png'))
  await update($, folder, () => ({ images: images.slice(0, 40), demo: demo ?? '' }))
}

/** The remaining lens error per check, with the flat area below each. Colours read on light and dark. */
export function chart(history: Live['history'], aligned: boolean): string {
  const [w, h, left, right, top, bottom] = [420, 150, 30, 30, 26, 108]
  const shown = history.slice(-6)
  const most = Math.max(0.1, ...shown.map(c => c.remaining))
  const x = (i: number) => (shown.length > 1 ? left + (i * (w - left - right)) / (shown.length - 1) : w / 2)
  const y = (v: number) => bottom - (v / most) * (bottom - top)
  const text = (at: number, down: number, words: string, rest = '') =>
    `<text x="${at.toFixed(0)}" y="${down.toFixed(0)}" text-anchor="middle" ${rest}>${words}</text>`
  const points = shown.map((c, i) => `${x(i).toFixed(1)},${y(c.remaining).toFixed(1)}`).join(' ')
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" font-family="system-ui, sans-serif" font-size="12" fill="#8a8f98">` +
    `<line x1="10" y1="${bottom}" x2="${w - 10}" y2="${bottom}" stroke="#8a8f98" stroke-opacity="0.4"/>` +
    `<polyline points="${points}" fill="none" stroke="#e8912d" stroke-width="2.5" stroke-linejoin="round"/>` +
    shown
      .map((c, i) => {
        const colour = aligned && i === shown.length - 1 ? '#3fa66a' : '#e8912d'
        return (
          `<circle cx="${x(i).toFixed(1)}" cy="${y(c.remaining).toFixed(1)}" r="5" fill="${colour}"/>` +
          text(x(i), y(c.remaining) - 11, c.remaining.toFixed(2), `font-weight="600" fill="${colour}"`) +
          text(x(i), bottom + 18, `check ${history.length - shown.length + i + 1}`) +
          text(x(i), bottom + 35, `${c.flat_mrad.toFixed(1)} mrad`)
        )
      })
      .join('') +
    '</svg>'
  )
}

export async function drawDesktop($: EngineInterface, e: DesktopPane, now: Live | null, picture: (name: string) => string | undefined) {
  const { Box, Text, Button, Image, Svg, Select, Progress, Link } = $.ui.resolve(e)
  const [pick, waiting, found] = [await read($, chosen), await read($, asked), await read($, folder)]
  const width = Math.max(24, e.props.bodyColumns)

  // The button writes the request into the chat as the person's own, so Claude does the work and explains it.
  const ask = (label: string, text: string) => () => {
    if (waiting) return
    const sent = $.prompt.submit({ text, asUser: true, consent: `Pressed ${label}` })
    void sent.then(r => (r.drop ? update($, asked, () => '') : undefined)).catch(() => update($, asked, () => ''))
    return update($, asked, () => label)
  }
  const action = ([label, text]: [string, string], isMain = false) => (
    <Button key={`do-${label}`} variant={isMain ? 'primary' : 'secondary'} onPress={ask(label, text)}>
      {label}
    </Button>
  )
  const start: [string, string] = ['Start microscope', 'Start the simulated microscope and take an image.']
  const open = (path: string): [string, string] => ['Open image', `Describe the image "${path}" with OmniMic.`]
  const chooser = found.images.length > 0 && (
    <Select
      key="open"
      label="Image"
      value={now?.image?.path && found.images.includes(now.image.path) ? now.image.path : ''}
      options={[{ value: '', label: 'Choose an image' }, ...found.images.map(p => ({ value: p, label: base(p) }))]}
      onSelect={path => (path ? ask(...open(path))() : undefined)}
    />
  )

  const tab: Tab | null = pick.tab ?? now?.active ?? null
  const latest = tab && now ? (now[tab] ?? null) : null
  const view = pick.isWhole && latest?.whole ? latest.whole : latest
  if (!now || !tab || !view || !view.steps.length) {
    return (
      <Box flexDirection="column" gap="md">
        <Text bold>OmniMic</Text>
        <Text>Open a microscope image, or align the simulated microscope.</Text>
        {waiting || now?.busy ? (
          <Progress label={now?.busy ?? `Asked Claude: ${waiting}`} />
        ) : (
          <Box flexDirection="row" flexWrap="wrap" gap="sm">
            {found.demo && (
              <Button key="demo" variant="primary" onPress={ask(...open(found.demo))}>
                Open demo image
              </Button>
            )}
            {action(start, !found.demo)}
          </Box>
        )}
        {chooser}
        <Text dimColor>Or type in the chat: describe the image /path/to/image.tif</Text>
      </Box>
    )
  }

  const turn = pick.turn ?? 0
  const wanted = tab === 'model' && (pick.step ?? 'tilt') === 'tilt' ? `tilt${turn}` : pick.step
  const step = view.steps.find(s => s.id === wanted) ?? view.steps.find(s => s.id === view.show) ?? view.steps[0]!
  const large = picture(step.file)
  const isGlance = e.props.placement === 'widget'
  // a column is about 8 px wide and a row about 19 px tall; the app keeps the picture's shape inside this box
  const room = isGlance ? 12 : Math.max(16, (e.props.scroll?.bodyRows || 44) - 20)
  const columns = Math.min(255, Math.floor(Math.min(width, (room * 2.3 * step.width) / step.height)))
  const rows = Math.max(4, Math.min(255, Math.round((columns * step.height) / step.width / 2.3)))
  const frame = large ? <Image source={{ png: large }} columns={columns} rows={rows} alt={`${step.label}: ${step.text}`} /> : <Text dimColor>Loading the picture</Text>
  const tag = view.simulated && (
    <Box backgroundColor="promptBorder" paddingX="sm">
      <Text bold>simulated</Text>
    </Box>
  )
  if (isGlance) {
    return (
      <Box flexDirection="column">
        {frame}
        <Box flexDirection="row" gap="sm">
          <Text>{step.label}</Text>
          {tag}
        </Box>
      </Box>
    )
  }

  const row = (pairs: [string, string][]) => (
    <Box flexDirection="row" flexWrap="wrap" columnGap="lg">
      {pairs.map(([name, value]) => (
        <Text>
          <Text dimColor>{name} </Text>
          {value}
        </Text>
      ))}
    </Box>
  )
  // a crop is chosen on the picture itself: the image in nine parts, each a button
  const tiles = tab === 'image' ? (view.tiles ?? []) : []
  const isCropping = pick.isCropping === true && tiles.length === 9 && !now.busy && !waiting
  const part = Math.floor((columns - 2) / 3)
  const grid = isCropping && (
    <Box flexDirection="column" gap={0.3}>
      {[0, 3, 6].map(from => (
        <Box flexDirection="row" gap={0.5}>
          {tiles.slice(from, from + 3).map((t, i) => {
            const png = picture(t.file)
            const where = PARTS[from + i]!
            return (
              <Button
                key={`crop-${from + i}`}
                plain
                label={where}
                onPress={ask('Crop', `Crop the image "${view.path}" with OmniMic to its ${where} part: x ${t.x}, y ${t.y}, width ${t.width}, height ${t.height} px.`)}
              >
                {png ? <Image source={{ png }} columns={part} rows={Math.max(2, Math.round((part * t.height) / t.width / 2.3))} alt={where} /> : <Text>{where}</Text>}
              </Button>
            )
          })}
        </Box>
      ))}
    </Box>
  )
  const quoted = `"${view.path}"`
  const isRunning = now.scope !== null
  const tabs = (['image', 'scope', 'model'] as const).filter(t => now[t])
  const actions: [string, string][] =
    tab === 'image'
      ? [
          ['Clean', `Clean up the image ${quoted} with OmniMic: find the defects, fill them in and remove noise and blur.`],
          ['Find defects', `Find the defects in the image ${quoted} with OmniMic.`],
          ['Restore', `Restore the image ${quoted} with OmniMic: remove noise and blur.`],
          ['Describe', `Describe the image ${quoted} with OmniMic.`],
        ]
      : [
          ['Correct', 'Correct the lens of the simulated microscope: let the model read the errors and adjust until it is aligned, then take the same image again.'],
          ['Read lens', 'Read the lens errors of the simulated microscope. Do not correct them yet.'],
          ['Take image', 'Take an image with the simulated microscope at its present settings.'],
        ]
  const last = now.history.at(-1)
  const header = (
    <Box flexDirection="row" justifyContent="space-between" alignItems="center" gap="sm" flexWrap="wrap">
      <Box flexDirection="row" gap="sm" alignItems="center">
        <Text bold wrap="truncate-middle">
          {view.name}
        </Text>
        {tag}
      </Box>
      {tabs.length > 1 && (
        <Box flexDirection="row" gap="xs">
          {tabs.map(t => (
            <Button key={`tab-${t}`} variant={t === tab ? 'primary' : 'secondary'} onPress={() => update($, chosen, () => ({ tab: t }))}>
              {{ image: 'Image', scope: 'Microscope', model: '3D' }[t]}
            </Button>
          ))}
        </Box>
      )}
    </Box>
  )

  // the structure was drawn from twelve directions; a page in the browser turns it freely
  if (tab === 'model') {
    const angle = pick.step ?? 'tilt'
    const look = (next: { step?: string; turn?: number }) => () => update($, chosen, () => ({ tab: 'model' as const, step: angle, turn, ...next }))
    return (
      <Box flexDirection="column" gap="sm">
        {header}
        {frame}
        <Text>
          <Text bold>3D structure</Text>
          <Text dimColor>{`  ${step.text}`}</Text>
        </Text>
        {view.doubt ? <Text color="warning">{view.doubt}</Text> : null}
        <Box flexDirection="row" flexWrap="wrap" gap="sm" alignItems="center">
          {(['top', 'tilt', 'side'] as const).map(v => (
            <Button key={`view-${v}`} variant={v === angle ? 'primary' : 'secondary'} onPress={look({ step: v })}>
              {{ top: 'Top', tilt: 'Tilt', side: 'Side' }[v]}
            </Button>
          ))}
          {angle === 'tilt' && (
            <Button key="turn-left" label="Turn left" onPress={look({ turn: (turn + 11) % 12 })} />
          )}
          {angle === 'tilt' && (
            <Button key="turn-right" label="Turn right" onPress={look({ turn: (turn + 1) % 12 })} />
          )}
          {now.page && <Link href={now.page} label="Turn it freely in the browser" />}
        </Box>
        {(now.busy || waiting) && <Progress label={now.busy ?? `Asked Claude: ${waiting}`} />}
        {row(view.numbers)}
        {view.spot && <Text dimColor>{`Shows ${view.spot.startsWith(view.name) ? 'the whole image' : `a ${view.spot}`}`}</Text>}
      </Box>
    )
  }

  return (
    <Box flexDirection="column" gap="sm">
      {header}

      {grid || frame}
      {isCropping ? (
        <Text bold>Press the part to keep</Text>
      ) : (
        <Text>
          <Text bold>{step.label}</Text>
          <Text dimColor>{`  ${step.text}`}</Text>
        </Text>
      )}

      {!isCropping && view.steps.length > 1 && (
        <Box flexDirection="row" flexWrap="wrap" gap="sm">
          {view.steps.map(s => {
            const small = picture(s.thumb)
            return (
              <Button key={`step-${s.id}`} label={s.label} plain onPress={() => update($, chosen, () => ({ tab, step: s.id, isWhole: pick.isWhole }))}>
                <Box flexDirection="column" alignItems="center">
                  {small && <Image source={{ png: small }} columns={9} rows={4} alt=" " />}
                  <Text bold={s.id === step.id} color={s.id === step.id ? 'claude' : undefined} dimColor={s.id !== step.id}>
                    {s.label}
                  </Text>
                </Box>
              </Button>
            )
          })}
        </Box>
      )}

      {now.busy || waiting ? (
        <Progress label={now.busy ?? `Asked Claude: ${waiting}`} />
      ) : (
        <Box flexDirection="row" flexWrap="wrap" gap="sm">
          {!isCropping && actions.map((a, i) => action(a, i === 0))}
          {!isCropping && tab === 'image' && view.crystal && action(['3D', `Show the atoms in the image ${quoted} in 3D with OmniMic. If the material is not clear from our chat, ask me first.`])}
          {tiles.length === 9 && (
            <Button key="crop" onPress={() => update($, chosen, () => ({ tab: 'image' as const, isWhole: pick.isWhole, isCropping: !isCropping }))}>
              {isCropping ? 'Cancel' : 'Crop'}
            </Button>
          )}
          {!isCropping && latest?.whole && (
            <Button key="whole" onPress={() => update($, chosen, () => ({ tab: 'image' as const, isWhole: !pick.isWhole }))}>
              {pick.isWhole ? 'Back to crop' : 'Whole image'}
            </Button>
          )}
        </Box>
      )}

      {view.numbers.length > 0 && view.estimates && <Text dimColor>Estimates by the model, not metadata</Text>}
      {view.numbers.length > 0 && row(view.numbers)}

      {tab === 'scope' && last && (
        <Box flexDirection="column">
          <Text>
            <Text bold>{view.aligned ? 'Aligned' : 'Not aligned'}</Text>
            <Text dimColor>{`  flat area ${last.flat_mrad.toFixed(1)} of 30 mrad (simulator's own check)`}</Text>
          </Text>
          <Text dimColor>Remaining lens error, estimated by the model (0 = aligned)</Text>
          <Svg
            source={chart(now.history, view.aligned ?? false)}
            alt={`Remaining lens error per check: ${now.history.map(c => c.remaining.toFixed(2)).join(', ')}. Flat area: ${now.history.map(c => `${c.flat_mrad.toFixed(1)} mrad`).join(', ')}.`}
          />
        </Box>
      )}
      {tab === 'scope' && now.knobs.length > 0 && (
        <Box flexDirection="column">
          <Text bold>Settings</Text>
          {now.knobs.map(([name, value]) => (
            <Box flexDirection="row" justifyContent="space-between" width={Math.min(width, 46)}>
              <Text dimColor>{name}</Text>
              <Text>{value}</Text>
            </Box>
          ))}
        </Box>
      )}

      {tab === 'image' && !now.busy && !waiting && (
        <Box flexDirection="row" flexWrap="wrap" gap="sm" alignItems="center">
          {chooser}
          {!isRunning && action(start)}
        </Box>
      )}
      {now.page && <Link href={now.page} label="Open in the browser" />}
    </Box>
  )
}
