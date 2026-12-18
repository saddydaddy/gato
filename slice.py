"""Нарезка спрайт-листов в один сжатый лист assets/cat.png + assets/cat.json.
Оба листа приводятся к одному масштабу (рост стоящего кота = TARGET px)."""
import json, numpy as np
from PIL import Image
from scipy import ndimage as ndi

TARGET = 36                      # рост стоящего кота в пикселях игры
CW, CH, CG = 176, 190, 160       # рабочая ячейка (полный размер), линия земли в ней
WO, HO, GO = 64, 64, 54          # итоговая ячейка и линия земли

# (файл, шаг центров, первый центр, {имя: (y0, y1)}, анимация для замера роста)
SOURCES = [
    ('assets/sheet.webp', 96.5, 184,
     {'run': (138, 252), 'jump': (278, 412), 'fallBack': (448, 562), 'fallFwd': (598, 712)}, 'jump'),
    ('assets/sheet2.webp', 92.1, 174,
     {'idle': (150, 300), 'roll': (385, 520), 'brake': (600, 741)}, 'idle'),
]
ORDER = ['idle', 'run', 'jump', 'fallBack', 'fallFwd', 'roll', 'brake']

def segment(im, y0, y1, centers):
    row = im[y0:y1]
    lum = 0.3*row[..., 0]+0.59*row[..., 1]+0.11*row[..., 2]
    sat = row.max(2)-row.min(2)
    fg = ndi.binary_opening(~((lum > 150) & (sat < 45)))
    fg[:, :int(centers[0]-52)] = False          # подпись строки
    lab, n = ndi.label(ndi.binary_dilation(fg, iterations=3))
    frames = [np.zeros(fg.shape, bool) for _ in range(12)]
    C = np.array(centers)
    for k in range(1, n+1):
        m = (lab == k) & fg
        if m.sum() < 25: continue
        yy, xx = np.nonzero(m)
        if xx.max()-xx.min() > 105:             # слипшиеся кадры — делим по столбцам
            idx = np.argmin(np.abs(xx[:, None]-C[None, :]), axis=1)
            for j in set(idx):
                mm = np.zeros(fg.shape, bool); mm[yy[idx == j], xx[idx == j]] = True; frames[j] |= mm
        else:
            frames[int(np.argmin(np.abs(xx.mean()-C)))] |= m
    return row, frames

rows_out = {}
for path, step, first, rows, ref in SOURCES:
    im = np.array(Image.open(path).convert('RGB')).astype(int)
    centers = [first+i*step for i in range(12)]
    seg = {n: segment(im, *yr, centers) for n, yr in rows.items()}
    # масштаб источника по росту стоящего кота
    rowd, fr = seg[ref]
    hts = [np.ptp(np.nonzero(m)[0])+1 for m in fr[10:] if m.any()]
    scale = TARGET/float(np.median(hts))
    print(path, 'стоящий рост', np.median(hts), 'scale', round(scale, 3))
    for name, (row, frames) in seg.items():
        bottoms = [np.nonzero(m)[0].max() if m.any() else 0 for m in frames]
        ground = int(np.median(bottoms)) if name == 'run' else int(np.median(bottoms[10:]))
        cells = []
        for i, m in enumerate(frames):
            cell = np.zeros((CH, CW, 4), np.uint8)
            if m.any():
                ys, xs = np.nonzero(m)
                shift = (ground-ys.max()) if name == 'run' else 0
                x0 = int(centers[i])-CW//2
                ty = ys+shift-ground+CG; tx = xs-x0
                ok = (tx >= 0) & (tx < CW) & (ty >= 0) & (ty < CH)
                cell[ty[ok], tx[ok], :3] = row[ys[ok], xs[ok]]; cell[ty[ok], tx[ok], 3] = 255
            big = Image.fromarray(cell).convert('RGBa')
            sw, sh = round(CW*scale), round(CH*scale)
            small = big.resize((sw, sh), Image.LANCZOS).convert('RGBA')
            a = np.array(small); a[..., 3] = np.where(a[..., 3] > 110, 255, 0)  # жёсткий альфа-край
            out = Image.new('RGBA', (WO, HO), (0, 0, 0, 0))
            out.paste(Image.fromarray(a), ((WO-sw)//2, GO-round(CG*scale)))
            cells.append(out)
        rows_out[name] = cells

sheet = Image.new('RGBA', (WO*12, HO*len(ORDER)), (0, 0, 0, 0))
meta = {'W': WO, 'H': HO, 'GO': GO, 'anims': {}}
for r, name in enumerate(ORDER):
    info = []
    for i, c in enumerate(rows_out[name]):
        sheet.paste(c, (i*WO, r*HO))
        al = np.array(c)[..., 3] > 0
        ys, xs = np.nonzero(al)
        if len(ys) == 0: info.append({'h': 0, 'sx': 0, 'w': 20}); continue
        b = ys.max(); low = ys >= b-2
        info.append({'h': int(max(0, GO-b-1)), 'sx': int(round(xs[low].mean()-WO/2)), 'w': int(xs.max()-xs.min()+1)})
    meta['anims'][name] = {'row': r, 'frames': info}
sheet.save('assets/cat.png')
json.dump(meta, open('assets/cat.json', 'w'))
bg = Image.new('RGBA', sheet.size, (255, 255, 255, 255)); bg.alpha_composite(sheet)
bg.convert('RGB').resize((sheet.width*2, sheet.height*2), Image.NEAREST).save('assets/_prev.png')
print('ok', sheet.size)
