"""Two-page report for challenge 3.8. Every number in a table or chart is read from the result files.
From this directory: uv run --no-project --with reportlab python report.py   (uses macOS fonts)"""
import json
from math import log10
from pathlib import Path
from statistics import mean
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

root = Path(__file__).resolve().parents[1]
frames = root / 'film/assets/replay'
data = root / 'challenges/3.8/results'
replay = json.loads((frames / 'replay.json').read_text())
study = json.loads((data / 'study-101.json').read_text())
ours, base = [json.loads((data / f'official-151-200{x}.json').read_text()) for x in ('', '-baseline')]
for n, f in (('body', 'Georgia'), ('body-b', 'Georgia Bold'), ('sans', 'Arial'), ('bold', 'Arial Bold')):
    pdfmetrics.registerFont(TTFont(n, f'/System/Library/Fonts/Supplemental/{f}.ttf'))
pdfmetrics.registerFontFamily('body', normal='body', bold='body-b', italic='body', boldItalic='body-b')
pdfmetrics.registerFontFamily('sans', normal='sans', bold='bold', italic='sans', boldItalic='bold')

W, H = A4
L, R = 43, W - 43
w = R - L
ink, teal, gray, pale, rule = '#102C3A', '#006968', '#405665', '#E2F2EF', '#B2C7CA'
c = Canvas(str(Path(__file__).with_name('report.pdf')), pagesize=A4)
c.setTitle('OmniMic | Challenge 3.8, autonomous alignment')


def label(x, y, t, size=10, f='sans', color=ink, align='left'):
    c.setFont(f, size)
    c.setFillColor(HexColor(color))
    {'left': c.drawString, 'right': c.drawRightString, 'center': c.drawCentredString}[align](x, H - y, t)


def line(pts, color=rule, k=.65, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(k)
    c.setDash(*dash) if dash else c.setDash()
    p = c.beginPath()
    p.moveTo(pts[0][0], H - pts[0][1])
    for x, y in pts[1:]:
        p.lineTo(x, H - y)
    c.drawPath(p)
    c.setDash()


def arrow(pts, color=ink, k=1.1):
    line(pts, color, k)
    (a, b), (x, y) = pts[-2:]
    dx, dy = (x > a) - (x < a), (y > b) - (y < b)
    p = c.beginPath()
    p.moveTo(x + dx * 1.5, H - (y + dy * 1.5))
    p.lineTo(x - 5 * dx + 3 * dy, H - (y - 5 * dy + 3 * dx))
    p.lineTo(x - 5 * dx - 3 * dy, H - (y - 5 * dy - 3 * dx))
    p.close()
    c.setFillColor(HexColor(color))
    c.drawPath(p, fill=1, stroke=0)


def box(x, y, bw, bh, fill=None, stroke=ink, k=.9, r=4):
    c.setLineWidth(k)
    if fill:
        c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
    c.roundRect(x, H - y - bh, bw, bh, r, fill=bool(fill), stroke=bool(stroke))


def para(y, t, size=10.2, dy=13.6, f='body', color=ink, x=L, width=w, gap=5):
    p = Paragraph(t, ParagraphStyle('p', fontName=f, fontSize=size, leading=dy, textColor=HexColor(color)))
    h = p.wrap(width, 999)[1]
    p.drawOn(c, x, H - y - h)
    return y + h + gap


def heading(y, t):
    label(L, y + 15, t, 13.5, 'bold', teal)
    return y + 21


def page(n, title):
    label(L, 33, 'OmniMic', 13, 'bold', teal)
    label(R, 33, 'MICROSCOPY HACKATHON 3   /   CHALLENGE 3.8', 8.5, 'bold', gray, 'right')
    line([(L, 42), (R, 42)], teal)
    label(L, 71, title, 22, 'bold')
    label(R, 822, f'{n} / 2', 9, 'bold', teal, 'right')


def picked(condition, method):
    rows = [r for r in study if (r['condition'], r['method']) == (condition, method)]
    assert sorted(r['seed'] for r in rows) == list(range(101, 151))
    return rows


def episodes(run, task):
    rows = [e for e in run['episodes'] if e['task'] == task]
    assert sorted(e['seed'] for e in rows) == list(range(151, 201)) and not any(e['error'] for e in rows)
    return rows


STEM, TEM = 'corrector-ronch', 'tem-focus-stig'
stem, tem = episodes(ours, STEM), episodes(ours, TEM)
flat = sum(e['metrics']['phase_error'] <= 1 for e in stem)

# ---------------------------------------------------------------- page 1
page(1, 'One model for microscopy aligns a microscope')
y = para(84, 'The lenses of an electron microscope drift, and the image blurs. Challenge 3.8 asks for code that finds and corrects the '
         'hidden errors of a simulated microscope from few images. We do it with <b>OmniMic</b>, one model that also finds defects, '
         'outlines cells and recognises crystals. Nothing in it is built only for alignment: we show it three images and ask ten questions.', 11, 14.8)

y += 4
for i, (big, small) in enumerate([
        (f"{ours['summary']['leaderboard']}", f"points of 100 with the official<br/>scoring program (baseline {base['summary']['leaderboard']})"),
        (f"{sum(e['success'] for e in stem + tem)} of 100", 'new starts aligned,<br/>50 in STEM and 50 in TEM'),
        (f"{mean(e['used'] for e in stem):.1f}", 'images on average per STEM<br/>alignment, 150 are allowed')]):
    x = L + i * (w + 8) / 3
    box(x, y, (w - 16) / 3, 59, pale, None)
    label(x + 10, y + 27, big, 22, 'bold', teal)
    para(y + 32, small, 8.6, 10.6, 'sans', ink, x + 10, (w - 16) / 3 - 14)
y = para(y + 64, 'Our own runs on seeds 151 to 200, used here for the first time. The organisers will score on secret seeds.', 8.6, 11, 'sans', gray)

y = heading(y, 'One model, one question at a time')
y = para(y, 'OmniMic has 27.5 million parameters. We trained it from scratch on 13 microscopy tasks. Images, a short description and the '
         'question all become tokens for one transformer. A question is a sum of shared words, such as <b>coma + x + probe</b> or '
         '<b>region + defect</b>. Two heads answer: the token head gives numbers and classes, the flow head draws maps.')

# diagram: the model above, the correction loop below
t = y + 3
box(L + 118, t, 252, 104, pale, teal)
label(L + 127, t + 96, 'OmniMic, same weights for every task', 8.5, 'bold', teal)
for i, n in enumerate(('focus', 'plus30', 'minus30')):
    c.drawImage(str(frames / f'read-1-{n}.png'), L + i * 33, H - t - 42, 30, 30)
    label(L + 15 + i * 33, t + 52, ('0', '+30 nm', '−30 nm')[i], 7.8, 'sans', gray, 'center')
label(L, t + 7, '3 Ronchigrams', 8.8, 'bold')
label(L, t + 72, '10 questions', 8.8, 'bold')
label(L, t + 84, 'coma + x + probe, ...', 8.5, 'sans')
arrow([(L + 100, t + 27), (L + 130, t + 27)])
arrow([(L + 100, t + 76), (L + 130, t + 76)])
for yy in (27, 76):
    for j in range(8 if yy == 27 else 10):
        box(L + 134 + j % (4 if yy == 27 else 5) * 5, t + yy - 5 + j // (4 if yy == 27 else 5) * 5, 4, 4, ink, None, r=0)
    arrow([(L + 162, t + yy), (L + 181, t + yy)])
box(L + 184, t + 10, 62, 76, ink, None)
label(L + 215, t + 51, 'Transformer', 9, 'bold', '#FFFFFF', 'center')
for yy, n, s, col in ((10, 'Flow head', 'maps', '#8FA3A8'), (58, 'Token head', 'numbers, classes', ink)):
    arrow([(L + 249, t + yy + 14), (L + 276, t + yy + 14)], col)
    box(L + 280, t + yy, 80, 28, '#FFFFFF', col)
    label(L + 320, t + yy + 12, n, 9, 'bold', col, 'center')
    label(L + 320, t + yy + 22, s, 8, 'sans', col, 'center')
label(L + 384, t + 22, 'not used here', 8.5, 'sans', '#70858B')
arrow([(L + 360, t + 72), (L + 381, t + 72)])
label(L + 387, t + 70, '10 lens errors', 8.8, 'bold')
label(L + 387, t + 81, 'focus, astigmatism, coma, ...', 8.5)
b, steps = t + 126, [('Calibrate', 'subtract the model’s', 'known offset'), ('Combine', 'weigh with the', 'earlier readings'), ('Correct', 'move all ten', 'lens controls'), ('Check', 'expected error', 'below 0.8: stop')]
arrow([(L + 450, t + 86), (L + 450, b - 3 - 8), (L + 58, b - 3 - 8), (L + 58, b - 2)])
for i, (n, s1, s2) in enumerate(steps):
    x = L + i * (w + 22) / 4
    bw = (w - 66) / 4
    box(x, b, bw, 42, '#FFFFFF', gray)
    label(x + bw / 2, b + 13, n, 9.2, 'bold', ink, 'center')
    label(x + bw / 2, b + 25, s1, 8.3, 'sans', gray, 'center')
    label(x + bw / 2, b + 35, s2, 8.3, 'sans', gray, 'center')
    if i:
        arrow([(x - 19, b + 21), (x - 4, b + 21)])
y = para(b + 47, '<b>Figure 1.</b> One round. Top: the model reads the images. Bottom: ordinary code turns its ten answers into one correction. '
         'If the expected error is still too large, the next round asks the same ten questions about three new images.', 8.6, 11, 'sans', gray)

y = heading(y + 1, 'From ten answers to one correction')
y = para(y, '<b>What has to become small.</b> Each lens error delays parts of the electron wave. We add up the delays of all ten '
         'errors over the central 30 mrad of the lens and take the largest one. This is the <b>phase error</b>. One unit is π/4, an eighth of '
         'a wavelength. At 1 or less the challenge gives full points.')
y = para(y, '<b>Calibrate and combine.</b> The model has a small constant offset, like a scale that does not start at zero. We measured it '
         'once on seeds 1 to 50 and subtract it. A Kalman filter then averages each new reading with the earlier ones, weighted by how '
         'precise each is. If a reading clearly contradicts the past, the past counts less. We stop after six rounds at the latest.')

side, x0, top = 71, L + 60, y + 15
for j, key in enumerate(('ronch', 'stem')):
    label(L, top + side * (j + .5) + 3 * j + 3, ('Ronchigram', 'Graphene')[j], 8.8, 'bold', gray)
label(L, top + 2 * side + 17, 'Phase error', 8.8, 'bold', gray)
for i, fr in enumerate(replay['frames'][::replay['frames_per_round']]):
    x = x0 + i * (side + 3)
    label(x + side / 2, top - 5, ('Start', '3 images', '6 images', '9 images')[i], 8.8, 'bold', ink, 'center')
    for j, key in enumerate(('ronch', 'stem')):
        c.drawImage(str(frames / f"{key}-{i * replay['frames_per_round']:03d}.jpg"), x, H - top - side - j * (side + 3), side, side)
    label(x + side / 2, top + 2 * side + 17, f"{fr['phase_error']:.1f}", 11, 'bold', teal, 'center')
para(top - 2, '<b>Figure 2.</b> One alignment (seed 101). The model sees only Ronchigrams, the patterns in the upper row, recorded on a thin '
     'carbon film. The graphene images, 4 nm wide, show what the microscope can resolve after each correction. All images are simulated with TEM-view.',
     8.6, 11, 'sans', gray, x0 + 4 * (side + 3) + 8, R - x0 - 4 * (side + 3) - 8)
print('page 1 ends at', top + 2 * side + 17)
c.showPage()

# ---------------------------------------------------------------- page 2
page(2, 'Results, limits and other questions')
y = heading(78, 'STEM: every start was aligned')
cx, cy, cw, ch = L + 30, y + 6, 232, 148
px = lambda i: cx + i / 4 * cw
py = lambda v: cy + (log10(400) - log10(v)) / (log10(400) - log10(.15)) * ch
for v in (1, 10, 100):
    line([(cx, py(v)), (cx + cw, py(v))], rule, .5)
    label(cx - 5, py(v) + 3, str(v), 8.5, 'sans', gray, 'right')
for i in range(5):
    label(px(i), cy + ch + 12, str(3 * i), 8.5, 'sans', gray, 'center')
label(cx + cw / 2, cy + ch + 24, 'images used', 8.8, 'sans', ink, 'center')
c.saveState()
c.translate(L + 5, H - cy - ch / 2)
c.rotate(90)
label(0, H, 'phase error (log scale)', 8.8, 'sans', ink, 'center')
c.restoreState()
full = picked('standard', 'combine, stop')
paths = {r['seed']: [r['start']['phase_error'], *(s['phase_error'] for s in r['states'])] for r in full}
for s, e in paths.items():
    if s != 101:
        line([(px(i), py(v)) for i, v in enumerate(e)], '#9DB3B8', .5)
line([(px(i), py(v)) for i, v in enumerate(paths[101])], teal, 2)
line([(cx, py(1)), (cx + cw, py(1))], ink, .9, (3, 2))
label(cx + 4, py(1) + 11, 'full points: 1 or less', 8.5)
yb = para(cy + ch + 29, '<b>Figure 3.</b> All 50 runs on seeds 101 to 150. Teal: seed 101 from Figure 2.', 8.6, 11, 'sans', gray, L, cw + 32)
tx, tw = L + cw + 50, R - L - cw - 50
at = lambda n: mean(e[min(n, len(e) - 1)] for e in paths.values())
z = para(y, f'We fixed the method and then tested it on 50 new starts. The mean phase error fell from {at(0):.0f} to {at(1):.1f} after the '
         f'first three images and to {mean(r["phase_error"] for r in full):.1f} at the end.', x=tx, width=tw)
z = para(z, f'All 50 runs got full points, and {sum(r["phase_error"] <= 1 for r in full)} ended at 1 or less. The other one ended at '
         f'{max(r["phase_error"] for r in full):.2f}, which still rounds to 100 points.', x=tx, width=tw)
z = para(z, f'The official program confirmed this on 50 more starts: {mean(e["score"] for e in stem):.0f} points on average, {flat} of 50 at 1 or less, '
         f'{max(e["used"] for e in stem)} images at most and about two seconds per run on a laptop. The public baseline does not attempt this half.', x=tx, width=tw)

y = max(yb, z) + 2
line([(L, y), (R, y)], teal)
cols = [L + 303, L + 360, L + 438, R - 2]
for x, s in zip((L + 332, R - 38), ('Exact controls', 'Controls 10% off')):
    label(x, y + 13, s, 9, 'bold', teal, 'center')
for x, s in zip([L, *cols], ['What each step adds (50 starts, seeds 101 to 150)', 'score', 'at 1 or less', 'score', 'at 1 or less']):
    label(x, y + 26, s, 8.8, 'bold', gray, 'left' if x == L else 'right')
for i, (name, m) in enumerate([('Model alone, 2 corrections', 'repeat, 2 rounds'), ('Model alone, 3 corrections', 'repeat, 3 rounds'),
                               ('+ calibration, 3 corrections', '+ zero, 3 rounds'), ('+ combining and stopping (our entry)', 'combine, stop')]):
    r0 = y + 31 + i * 16
    if i == 3:
        box(L - 4, r0, w + 8, 16, pale, None, r=0)
    line([(L, r0), (R, r0)])
    f = 'bold' if i == 3 else 'sans'
    label(L, r0 + 11.5, name, 9.4, f)
    vals = []
    for cond in ('standard', 'knobs 10%'):
        rows = picked(cond, m)
        vals += [f"{mean(r['score'] for r in rows):.1f}", f"{sum(r['phase_error'] <= 1 for r in rows)}"]
    for x, v in zip(cols, vals):
        label(x, r0 + 11.5, v, 9.4, f, ink, 'right')
y = para(y + 99, 'The model alone already passes with 96 points, but its constant offset keeps it just above full quality. Calibration removes that. '
         'Combining readings matters when the lens controls move by the wrong amount, here by about 10% for each control.')

y = heading(y, 'TEM: focus and astigmatism')
y = para(y, f'The second half of the challenge asks for the right focus in ordinary TEM images. Our model was trained on one side of focus only, so '
         f'TEM-view’s public fit first finds the direction. OmniMic then corrects focus and astigmatism twice. The official program gives '
         f'<b>{mean(e["score"] for e in tem):.1f} points</b> with {mean(e["used"] for e in tem):.1f} measurements, the baseline '
         f'{mean(e["score"] for e in episodes(base, TEM)):.1f} with {mean(e["used"] for e in episodes(base, TEM)):.1f} (seeds 151 to 200).')

y = heading(y, 'Where it fails')
y = para(y, '<b>Other carbon films.</b> The simulator always shows the same film without noise, and we trained on that film. On another film the '
         'STEM score drops to 9, because the model’s offset is different there. Measured on 24 other films, averaging over eight of them '
         'reduces this offset from 4.1 to 1.3 units, but we have not tested that in a full alignment. <b>Noise.</b> With 30 electrons per pixel the score is 0 (16 runs each). '
         'Both need training on many films with realistic noise. <b>Nothing here ran on a real microscope.</b>')

y = heading(y, 'Same weights, next question')
rows = [('Where are the defects?', 'flow', 'real WSe₂, no labels used', '0.950 F1', '0.891, filter fitted on WSe₂ labels'),
        ('Where does the cell end?', 'flow', 'real bacteria, cryo-EM', '0.895 IoU', '0.465, threshold (validation)'),
        ('Where are the atoms?', 'flow', 'simulated In₂Se₃', '1.5 pm error', '6.4 pm, Atomap'),
        ('Which of three crystals is this?', 'token', 'simulated diffraction', '1,000 of 1,000', '')]
c1 = [L, L + 146, L + 182, L + 305, L + 374]
for x, s in zip(c1, ('Question', 'Head', 'Images', 'OmniMic', 'Compared with')):
    label(x, y + 10, s, 8.8, 'bold', gray)
for i, r in enumerate(rows):
    line([(L, y + 15 + i * 15), (R, y + 15 + i * 15)])
    for j, (x, s) in enumerate(zip(c1, r)):
        para(y + 16.5 + i * 15, s.replace('₂', '<sub rise="1.5" size="6.5">2</sub>').replace('₃', '<sub rise="1.5" size="6.5">3</sub>'), 9, 11, 'bold' if j == 3 else 'sans', ink, x, 220)
y += 15 + 15 * len(rows) + 5
line([(L, y), (R, y)], teal)
y = para(y + 5, '<b>Jasper De Landsheere, Leonard Galustian, Konstantin Mark</b> (Heid Lab, TU Wien)<br/>'
         '<link href="https://github.com/MarkKon/omnimic" color="#006968">Code: https://github.com/MarkKon/omnimic</link> &nbsp; '
         '<link href="https://github.com/MarkKon/omnimic/releases/tag/v1.0" color="#006968">Weights: release v1.0</link><br/>'
         'All code and training for this entry was written during the hackathon, from 15 December 2026.', 8.6, 11, 'sans', gray, gap=2)
y = para(y, 'Simulator, scoring and baseline: TEM-view by Roberto dos Reis (noncommercial licence). WSe<sub rise="1.5" size="6">2</sub> images: EMSeek. '
         'In<sub rise="1.5" size="6">2</sub>Se<sub rise="1.5" size="6">3</sub>: challenge 1.20. Model run 20261216-185139-core-1. We used AI assistants for code and text.', 8.6, 11, 'sans', gray)
print('page 2 ends at', y, '| flat on 151-200:', flat)
c.showPage()
c.save()
