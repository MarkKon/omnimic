// The live view beside the chat: shows what the OmniMic server last did. The server writes live.json and the pictures; this only reads them.
import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

import type { Live } from '../types'
import { drawDesktop, endRequest, lookAround, showNewest } from './desktop'

const PANE = 'omnimic-live'
const TITLE = 'OmniMic live view'
const path = atom({ plugin: 'omnimic', key: 'path' } as const, '', { shape: 'path-1' })
const live = atom({ plugin: 'omnimic', key: 'live' } as const, null, { shape: 'live-2' })

const pictures = new Map<string, string>()
let timer: ReturnType<EngineInterface['clock']['every']> | undefined
const stop = () => {
  timer?.cancel()
  timer = undefined
}

async function refresh($: EngineInterface, file: string, seen: { version: number }) {
  const now = JSON.parse(await $.fs.read(file)) as Live
  if (now.version === seen.version) return
  const dir = file.slice(0, file.lastIndexOf('/'))
  const views = [now.image, now.image?.whole, now.scope]
  const names = [
    ...now.panels.map(p => p.file),
    ...(now.model?.steps ?? []).map(s => s.file),
    ...views.flatMap(v => [...(v?.steps ?? []).flatMap(s => [s.file, s.thumb]), ...(v?.tiles ?? []).map(t => t.file)]),
  ]
  for (const name of names) {
    const key = `${dir}/${name}`
    if (!pictures.has(key)) pictures.set(key, (await $.fs.read(key, { as: 'bytes' })).base64)
  }
  const keep = new Set(names.map(name => `${dir}/${name}`))
  for (const key of pictures.keys()) if (!keep.has(key)) pictures.delete(key)
  seen.version = now.version
  const before = await read($, live)
  if (before?.shown !== now.shown) await showNewest($)
  await update($, live, () => now)
}

function follow($: EngineInterface, file: string) {
  stop()
  const seen = { version: -1 }
  let isReading = false
  let misses = 0
  timer = $.clock.every(250, async () => {
    if (isReading) return
    isReading = true
    try {
      await refresh($, file, seen)
      misses = 0
    } catch {
      if (++misses > 20) stop() // the server is gone; the last picture stays
    }
    isReading = false
  })
}

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    await $.command.register({ name: 'omnimic-live', description: 'Open the OmniMic live view beside the chat' })
    await endRequest($)
    await lookAround($, e.cwd)
    const file = await read($, path)
    if (file) follow($, file)
    return next(e)
  })

  on('command.run', { command: 'omnimic-live' }, async $ => {
    const { isPlaced } = await $.ui.open({ id: PANE, title: TITLE })
    const page = (await read($, live))?.page
    const where = page ? ` The same view is at ${page}.` : ''
    return { text: (isPlaced ? 'Live view opened.' : 'This window cannot show the pane.') + where }
  })

  on('turn.complete', async ($, e, next) => {
    await endRequest($)
    return next(e)
  })

  on('tool.call', async ($, e, next) => {
    if (!/omnimic__/.test(e.tool)) return next(e)
    void $.ui.open({ id: PANE, title: TITLE })
    const ran = await next(e)
    // every result names its live.json; one Claude Code session has one server, so this changes only after a restart
    const found = /[^"\\]*omnimic-live-[^"\\]*live\.json/.exec(JSON.stringify(ran.result ?? ran.text ?? ''))?.[0]
    if (found && (found !== (await read($, path)) || !timer)) {
      await update($, path, () => found)
      follow($, found)
    }
    return ran
  })

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const now = await read($, live)
    if (e.surface === 'desktop') {
      const file = await read($, path)
      return drawDesktop($, e, now, name => pictures.get(`${file.slice(0, file.lastIndexOf('/'))}/${name}`))
    }
    const { Box, Text, Image, Link } = $.ui.resolve(e)
    if (!now) return <Text dimColor>Waiting for the first OmniMic tool call.</Text>

    const file = await read($, path)
    const dir = file.slice(0, file.lastIndexOf('/'))
    const width = Math.max(16, e.props.bodyColumns)
    const isGlance = e.props.placement === 'widget'
    const textRows = isGlance ? 2 : 7 + now.numbers.length + now.knobs.length + now.history.length
    const room = Math.max(12, (e.props.scroll?.bodyRows || 40) - textRows)
    const shown = now.panels.slice(0, isGlance ? 1 : 4)

    // as many pictures side by side as makes them largest; a cell is about twice as tall as wide
    let best = { perRow: 1, columns: 8 }
    for (let perRow = 1; perRow <= shown.length; perRow++) {
      const rows = Math.ceil(shown.length / perRow)
      const ratio = shown[0] ? shown[0].height / shown[0].width : 1
      const columns = Math.floor(Math.min(width / perRow - 1, (2 * room) / rows / ratio))
      if (columns > best.columns) best = { perRow, columns }
    }
    const grid = []
    for (let i = 0; i < shown.length; i += best.perRow) grid.push(shown.slice(i, i + best.perRow))
    const top = Math.max(0.1, ...now.history.map(check => check.remaining))
    const pair = ([name, value]: [string, string]) => (
      <Box flexDirection="row" justifyContent="space-between" width={Math.min(width, 64)}>
        <Text dimColor>{name}</Text>
        <Text>{value}</Text>
      </Box>
    )

    return (
      <Box flexDirection="column">
        <Text bold>
          {now.title}
          {now.simulated ? '  (simulated)' : ''}
        </Text>
        {grid.map(row => (
          <Box flexDirection="row" gap={1}>
            {row.map(p => {
              const png = pictures.get(`${dir}/${p.file}`)
              const rows = Math.max(4, Math.round((best.columns * p.height) / p.width / 2))
              return png ? (
                <Image source={{ png }} columns={Math.min(255, best.columns)} rows={Math.min(255, rows)} alt={`${now.title}. This terminal shows no pictures; see ${now.page}`} />
              ) : (
                <Text dimColor>loading the picture</Text>
              )
            })}
          </Box>
        ))}
        <Text color="warning">{now.busy ? `${now.busy} ...` : ' '}</Text>
        {!isGlance && now.numbers.map(pair)}
        {!isGlance && now.history.length > 0 && (
          <Box flexDirection="column" marginTop={1}>
            <Text dimColor>Remaining lens error, 0 = aligned</Text>
            {now.history.map((check, i) => (
              <Text>
                {`check ${i + 1}  ${check.remaining.toFixed(2)}  `}
                <Text color={check.remaining < 0.05 ? 'success' : 'warning'}>{'█'.repeat(Math.max(1, Math.round((24 * check.remaining) / top)))}</Text>
                {`  flat ${check.flat_mrad.toFixed(0)} mrad`}
              </Text>
            ))}
          </Box>
        )}
        {!isGlance && now.knobs.length > 0 && <Box marginTop={1} flexDirection="column">
            <Text dimColor>Simulated microscope settings</Text>
            {now.knobs.map(pair)}
          </Box>}
        {!isGlance && now.note !== '' && <Text dimColor>{now.note}</Text>}
        {!isGlance && now.page && <Link href={now.page} label={now.page} />}
      </Box>
    )
  })
}
