// The hackathon kit's headless TEM-view: every call of TEM-view's scripting interface (js/scripting.js), plus
// the instrument profile (js/profile.js), so teams can simulate a particular microscope and fit one to data.
// Same JSON-lines protocol as TEM-view's tools/temview-py/temview/driver.mjs. TEM-view itself is not modified.
import { createInterface } from 'node:readline';
import { existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = resolve(process.env.TEMVIEW_ROOT ?? '');
if (!existsSync(join(root, 'js', 'sim.js'))) {
  process.stdout.write(JSON.stringify({ id: 0, error: `TEM-view not found at ${root}: set TEMVIEW_ROOT` }) + '\n');
  process.exit(1);
}
const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore, b64 }, { describe }, prof, { fitCTF }] = await Promise.all(
  [mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js'), mod('profile.js'), mod('calibrate.js')]);

const S = defaultState();
S.mode = 'tem'; S.spec = 'au';
const sim = new Sim(S);
ops.specState(S, sim, 'au');
S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return op.op === 'analyze' ? (op.result ?? { error: op.error }) : describe(op); };
const api = { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) };
const core = new ScriptCore({ name: 'hackathon-kit', S, sim, run, busy: () => null, scenarioApi: api });

const extra = {
  profile_get() { return structuredClone(S.profile); },
  profile_fields() { return { format: prof.PROFILE_FORMAT, presets: Object.keys(prof.PRESETS), fields: prof.FIELDS.map(([key, label, unit, min, max]) => ({ key, label, unit, min, max })) }; },
  // as the exhibit's setProfile (js/main.js): the profile, its Cs, its corrector, then a fresh simulation
  profile_set({ profile }) {
    const pr = prof.sanitizeProfile(profile);
    S.profile = pr; S.csUnc = pr.CsUnc; S.corrector = pr.corrector;
    sim.invalidate('profile'); sim.invalidate('all');
    return structuredClone(pr);
  },
  profile_preset({ key }) { return extra.profile_set({ profile: prof.newProfile(key) }); },
  // a pristine specimen: repairs knock-on holes and clears the accumulated dose, as a new grid square would
  fresh_specimen() { sim.restoreSpecimen(); sim.freshArea(); return { fresh: true }; },
  // TEM-view's CTF fitter (the emskills ctf-fitter) on any image: float32 bytes, base64
  fit_ctf_image({ b64img, w, h, pixA, kV, Cs_mm }) {
    const buf = Buffer.from(b64img, 'base64'), img = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    const f = fitCTF(img, w, h, { pixA, kV, CsA: Cs_mm * 1e7 });
    const r = (v, d) => +(+v).toFixed(d);
    return { defocus_nm: r(f.df / 10, 1), astigmatism_nm: r(f.A1 / 10, 1), astigmatism_deg: r(f.A1a, 1), fit_resolution_A: r(f.fitRes, 2), score: r(f.score, 3) };
  },
};

const enc = (v) => (v instanceof Uint8Array ? { $bytes: b64(v) } : Array.isArray(v) ? v.map(enc) : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, enc(x)])) : v);
const send = (o) => process.stdout.write(JSON.stringify(o) + '\n');
send({ id: 0, result: { ready: true, root } });
for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  let m; try { m = JSON.parse(line); } catch { send({ id: null, error: 'not JSON' }); continue; }
  try { send({ id: m.id, result: enc(extra[m.call] ? extra[m.call](m.args ?? {}) : core.call(m.call, m.args)) }); }
  catch (e) { send({ id: m.id, error: e.message ?? String(e) }); }
}
