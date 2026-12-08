"""Genera el PDF del informe final con el mismo formato que el anteproyecto (TP de la Facultad), desde contenido.xml.

    python3 documents/informe_final/figuras.py     # figuras a partir de results/gemma4
    python3 documents/informe_final/generar.py

Elementos de contenido.xml (los mismos del anteproyecto más figuras, tablas con anchos y diagramas):
  <paragraph heading='2|3' formula='1'>, <list kind='ordered|bullet'>, <table anchos='.3,.7'>,
  <figure src='figuras/x.png' ancho='.8'>epígrafe</figure>, <embed name='flujo|causas'/>, <ig/>
"""
import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle as PS
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether, ListFlowable, ListItem,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table)
from reportlab.platypus.tableofcontents import TableOfContents

AQUI = Path(__file__).parent
ROOT = AQUI.parents[1]
LOGO = AQUI.parent / 'anteproyecto_gemma' / 'logo_uncuyo_fi.png'
D = '/usr/share/fonts/truetype/liberation/Liberation'
for n, f in dict(S='Sans-Regular', SB='Sans-Bold', SI='Sans-Italic', SBI='Sans-BoldItalic', M='Mono-Regular').items():
    pdfmetrics.registerFont(TTFont(n, f'{D}{f}.ttf'))
pdfmetrics.registerFontFamily('S', normal='S', bold='SB', italic='SI', boldItalic='SBI')
AZUL, CELESTE, FONDO, GRIS, PIE = map(HexColor, ('#1F487C', '#0070C0', '#EEF3F9', '#A6A6A6', '#595959'))
SENT = {'NEG': HexColor('#d0473b'), 'NEU': HexColor('#8c96a1'), 'POS': HexColor('#2f6fc0')}
ML, W = 56.69, 481.89
base = PS('b', fontName='S', fontSize=10, leading=13.5, alignment=4, spaceAfter=6)
h2 = PS('h2', fontName='SB', fontSize=15, leading=19, textColor=AZUL, spaceBefore=10, spaceAfter=5, keepWithNext=0)
h3 = PS('h3', fontName='S', fontSize=12.5, leading=16, textColor=CELESTE, spaceBefore=6, spaceAfter=4, keepWithNext=0)
intro = PS('i', parent=base, keepWithNext=1)
item = PS('li', parent=base, spaceAfter=3)
celda = PS('c', fontName='S', fontSize=8, leading=10)
cab = PS('ch', fontName='SB', fontSize=7.8, leading=9.5, textColor=white, alignment=1)
centro = PS('ct', parent=base, alignment=1, spaceAfter=8, spaceBefore=2)
epigrafe = PS('ep', fontName='SI', fontSize=8.5, leading=11, textColor=PIE, alignment=1, spaceBefore=3, spaceAfter=10)
resumen = PS('rs', parent=base, leftIndent=18, rightIndent=18, fontSize=10.5, leading=15.5)


def rec(e):
    s = escape(e.text or '') + ''.join(rec(c) + escape(c.tail or '') for c in e)
    return {'bold': f'<b>{s}</b>', 'italic': f'<i>{s}</i>', 'code': f'<font name="M" size="9">{s}</font>',
            'link': f'<a href="{escape(e.get("href", ""))}" color="#0070C0">{s}</a>', 'br': '<br/>'}.get(e.tag, s)


def inline(p):
    out = ''.join(rec(t) for t in p if t.tag == 'text')
    for a, b in {'ᵢ': '<sub rise=2 size=7>i</sub>', '₀': '<sub rise=3 size=7>0</sub>', '¹': '<super rise=4 size=7>1</super>'}.items():
        out = out.replace(a, b)
    for a, b in (('⁵', '5'), ('⁴', '4')):
        out = out.replace('10⁻' + a, f'10<super rise=4 size=7>-{b}</super>')
    return out.replace(' %', ' %')


class Cajas(Flowable):
    """Diagrama en bloques genérico: cajas en una grilla de filas × 3 columnas, flechas y etiquetas."""
    BW, BH, GY, TOP = 138, 38, 24, 14

    def __init__(self, filas, cajas, flechas, etiquetas=(), fuertes=(), punteadas=(), extra=None):
        super().__init__()
        self.filas, self.cajas, self.flechas, self.etqs = filas, cajas, flechas, etiquetas
        self.fuertes, self.punteadas, self.extra = set(fuertes), set(punteadas), extra

    def wrap(self, *_):
        self.width, self.height = W, self.TOP + len(self.filas) * self.BH + (len(self.filas) - 1) * self.GY + 26
        return self.width, self.height

    def xc(self, col):
        return self.BW / 2 + col * (self.BW + (W - 3 * self.BW) / 2)

    def yc(self, fila):
        return self.height - self.TOP - self.BH / 2 - self.filas.index(fila) * (self.BH + self.GY)

    def flecha(self, x1, y1, x2, y2, guiones=False):
        c = self.canv
        c.setStrokeColor(AZUL); c.setFillColor(AZUL); c.setLineWidth(.8)
        c.setDash(3, 2) if guiones else c.setDash()
        c.line(x1, y1, x2, y2); c.setDash()
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        p = c.beginPath(); p.moveTo(x2, y2)
        p.lineTo(x2 - 5 * dx - 2.5 * dy, y2 - 5 * dy - 2.5 * dx); p.lineTo(x2 - 5 * dx + 2.5 * dy, y2 - 5 * dy + 2.5 * dx)
        p.close(); c.drawPath(p, 0, 1)

    def borde(self, caja, lado):
        f, col = caja
        return {'r': (self.xc(col) + self.BW / 2, self.yc(f)), 'l': (self.xc(col) - self.BW / 2, self.yc(f)),
                't': (self.xc(col), self.yc(f) + self.BH / 2), 'b': (self.xc(col), self.yc(f) - self.BH / 2)}[lado]

    def etiqueta(self, x, y, s, centro=True):
        c = self.canv; c.setFillColor(PIE); c.setFont('S', 7.4)
        (c.drawCentredString if centro else c.drawString)(x, y, s)

    def draw(self):
        c, bw, bh = self.canv, self.BW, self.BH
        for k, lineas in self.cajas.items():
            fila, col = k
            fuerte = k in self.fuertes
            x, y = self.xc(col) - bw / 2, self.yc(fila) - bh / 2
            c.setFillColor(AZUL if fuerte else white); c.setStrokeColor(AZUL if fuerte else GRIS); c.setLineWidth(.6)
            c.setDash(3, 2) if k in self.punteadas else c.setDash()
            c.roundRect(x, y, bw, bh, 3, 1, 1); c.setDash()
            lineas = [l for l in lineas if l]
            for i, l in enumerate(lineas):
                c.setFillColor(white if fuerte else black if not i else PIE); c.setFont('SB' if not i else 'S', 8.2 if not i else 7.4)
                c.drawCentredString(x + bw / 2, y + bh / 2 + 4.5 * (len(lineas) - 1) - 9 * i - 2.5, l)
        for a, la, b, lb, *g in self.flechas:
            self.flecha(*self.borde(a, la), *self.borde(b, lb), guiones=bool(g))
        for x, y, s, *ctr in self.etqs:
            self.etiqueta(x(self) if callable(x) else x, y(self) if callable(y) else y, s, not ctr)
        if self.extra:
            self.extra(self)


def flujo():
    """Procesamiento: entrenamiento (fila t) y uso (filas m, x, v). Es el diagrama del anteproyecto, actualizado."""
    cajas = {('t', 0): ('Tweets de Cardiff', '1.839 entrenamiento', '324 validación'),
             ('t', 1): ('Genético + QLoRA', '8 genes, 29 evaluaciones', 'fitness: F1 en validación'),
             ('t', 2): ('Adaptador LoRA', 'r = 64 en el MLP', '103 M parámetros'),
             ('m', 0): ('Comentario', 'web (WhatsApp, próximo)', ''),
             ('m', 1): ('Gemma 4 E4B', 'modelo base en 4 bits', 'solo texto'),
             ('m', 2): ('Sentimiento', 'logits de 3 tokens', 'NEG, NEU o POS'),
             ('x', 0): ('Taxonomía de causas', 'temas con nombres neutros', 'candidatas por e5'),
             ('x', 1): ('JSON de causas', '¿es sobre el hospital?', 'causa, polaridad, evidencia'),
             ('x', 2): ('Integrated Gradients', 'aporte estimado de cada', 'palabra (bajo demanda)'),
             ('v', 1): ('Validaciones', 'literal, esquema, consistencia', '1 reintento o revisión'),
             ('v', 2): ('Fusión por similitud', 'e5 ≥ 0,92: alias', 'si no: causa nueva')}

    def extra(d):
        c, bh = d.canv, d.BH
        yb = d.yc('v') - bh / 2 - 12
        c.setStrokeColor(AZUL); c.setLineWidth(.8)
        c.line(d.xc(2), d.yc('v') - bh / 2, d.xc(2), yb); c.line(d.xc(2), yb, d.xc(0), yb)
        d.flecha(d.xc(0), yb, d.xc(0), d.yc('x') - bh / 2)
        d.etiqueta(d.xc(1), yb - 10, 'actualiza la taxonomía')
        d.etiqueta((d.xc(1) + d.xc(2)) / 2, d.yc('m') + bh / 2 + 6, 'con adaptador')
        d.etiqueta(d.xc(1) + 5, (d.yc('m') + d.yc('x')) / 2 - 2.5, 'sin adaptador (llama.cpp)', False)
        d.etiqueta((d.xc(0) + d.xc(1)) / 2, d.yc('x') + bh / 2 + 6, 'candidatas')

    F = [(('t', 0), 'r', ('t', 1), 'l'), (('t', 1), 'r', ('t', 2), 'l'), (('t', 2), 'b', ('m', 2), 't'),
         (('m', 0), 'r', ('m', 1), 'l'), (('m', 1), 'r', ('m', 2), 'l'), (('m', 2), 'b', ('x', 2), 't'),
         (('m', 1), 'b', ('x', 1), 't'), (('x', 1), 'b', ('v', 1), 't'), (('v', 1), 'r', ('v', 2), 'l'),
         (('x', 0), 'r', ('x', 1), 'l')]
    d = Cajas('tmxv', cajas, F, fuertes=[('m', 1)], extra=extra)
    d.height_extra = 8
    return d


def causas():
    """Proceso de causas raíz: candidatas -> Gemma -> validación -> unificación -> taxonomía (que vuelve a las candidatas)."""
    cajas = {('p', 0): ('1. Buscar candidatas', 'e5: 12 temas más parecidos', '+ 4 más frecuentes'),
             ('p', 1): ('2. Gemma sin adaptador', 'evidencia y polaridad;', '¿encaja en una candidata?'),
             ('p', 2): ('3. Validación', 'literal, esquema, coherencia', '1 reintento o «revisar»'),
             ('q', 0): ('Taxonomía', 'temas con nombre neutro', 'y sus alias'),
             ('q', 1): ('Menciones', 'tema, polaridad, evidencia', '→ panel por tema'),
             ('q', 2): ('4. Unificación', 'tema nuevo con sim. ≥ 0,92:', 'se une al existente')}

    def extra(d):
        c, bh = d.canv, d.BH
        d.flecha(d.xc(0), d.height - 1, d.xc(0), d.yc('p') + bh / 2)
        d.etiqueta(d.xc(0) + 5, d.height - 12, 'comentario', False)
        yb = d.yc('q') - bh / 2 - 12
        c.setStrokeColor(AZUL); c.setLineWidth(.8)
        c.line(d.xc(2), d.yc('q') - bh / 2, d.xc(2), yb); c.line(d.xc(2), yb, d.xc(0), yb)
        d.flecha(d.xc(0), yb, d.xc(0), d.yc('q') - bh / 2)
        d.etiqueta(d.xc(1), yb - 10, 'si no se unifica: tema nuevo')
        d.etiqueta(d.xc(0) + 5, (d.yc('p') + d.yc('q')) / 2 - 2.5, 'temas existentes', False)
        d.etiqueta(d.xc(2) + 5, (d.yc('p') + d.yc('q')) / 2 - 2.5, 'causas aceptadas', False)

    F = [(('p', 0), 'r', ('p', 1), 'l'), (('p', 1), 'r', ('p', 2), 'l'), (('p', 2), 'b', ('q', 2), 't'),
         (('q', 2), 'l', ('q', 1), 'r'), (('q', 0), 't', ('p', 0), 'b')]
    d = Cajas('pq', cajas, F, fuertes=[('p', 1)], extra=extra)
    d.TOP = 26
    return d


def ejemplo_ig():
    """Atribuciones de IG por palabra, coloreadas por signo (results/gemma4/evaluacion/ig_ejemplos.json)."""
    f = ROOT / 'results' / 'gemma4' / 'evaluacion' / 'ig_ejemplos.json'
    if not f.exists():
        return Paragraph('[falta results/gemma4/evaluacion/ig_ejemplos.json]', base)
    datos = json.loads(f.read_text())
    filas = []
    for e in datos:
        m = max(abs(a) for _, a in e['palabras']) or 1
        partes = []
        for w, a in e['palabras']:
            t = min(1, abs(a) / m) * .85
            col = SENT['POS'] if a > 0 else SENT['NEG']
            r, g, b = (1 - t) + t * col.red, (1 - t) + t * col.green, (1 - t) + t * col.blue
            fg = '#ffffff' if t > .5 else '#222222'
            partes.append(f'<font backColor="#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}" color="{fg}">&nbsp;{escape(w)}&nbsp;</font>')
        filas.append([Paragraph(f'<b>{e["pred"]}</b><br/><font size="7" color="#595959">p = {f"{e['p']:.2f}".replace(".", ",")}</font>', PS('ig0', fontName='S', fontSize=8.5, leading=11, alignment=1)),
                      Paragraph(' '.join(partes), PS('ig', fontName='S', fontSize=9, leading=15))])
    t = Table(filas, [W * .13, W * .87], spaceBefore=2, spaceAfter=2)
    t.setStyle([('GRID', (0, 0), (-1, -1), .4, GRIS), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)])
    return t


def tabla(t):
    filas = [[Paragraph(inline(c.find('paragraph')).replace('size="9"', 'size="7.5"'), cab if not i else celda) for c in r] for i, r in enumerate(t)]
    n = len(t[0])
    anchos = [float(a) for a in t.get('anchos').split(',')] if t.get('anchos') else [1 / n] * n
    tb = Table(filas, [W * a for a in anchos], repeatRows=1, spaceBefore=2, spaceAfter=9)
    estilo = [('GRID', (0, 0), (-1, -1), .4, GRIS), ('BACKGROUND', (0, 0), (-1, 0), AZUL), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
              ('VALIGN', (0, 0), (-1, 0), 'MIDDLE'), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, FONDO]),
              ('LEFTPADDING', (0, 0), (-1, -1), 3.5), ('RIGHTPADDING', (0, 0), (-1, -1), 3.5),
              ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
    spans = [(j, i, int(c.get('filas'))) for i, r in enumerate(t) for j, c in enumerate(r) if c.get('filas')]
    for j, i, k in spans:   # celda que ocupa k filas (las celdas tapadas van vacías)
        estilo.append(('SPAN', (j, i), (j, i + k - 1)))
    if spans:               # fondo alternado por grupo, no por fila
        estilo.append(('ROWBACKGROUNDS', (0, 1), (-1, -1), [white]))
        for g, (j, i, k) in enumerate(x for x in spans if x[0] == 0):
            if g % 2:
                estilo.append(('BACKGROUND', (0, i), (-1, i + k - 1), FONDO))
    if t.get('destacar'):   # fila a destacar en negrita suave
        k = int(t.get('destacar'))
        estilo.append(('BACKGROUND', (0, k), (-1, k), HexColor('#DCE6F2')))
    tb.setStyle(estilo)
    return KeepTogether([tb]) if len(t) <= 8 else tb


def figura(e):
    src = AQUI / e.get('src')
    ancho = W * float(e.get('ancho', 1))
    iw, ih = ImageReader(str(src)).getSize()
    img = Image(str(src), ancho, ancho * ih / iw)
    return KeepTogether([img, Paragraph(inline(e), epigrafe)])


raiz = list(ET.parse(AQUI / 'contenido.xml').getroot())
ps = lambda n, f, s, l, c, a: PS(n, fontName=f, fontSize=s, leading=l, textColor=c, alignment=1, spaceAfter=a)
H = [Spacer(1, 150),   # portada: el título baja hacia el centro y el resumen ocupa la mitad inferior
     Paragraph('Informe de Proyecto Final', ps('t', 'SB', 26, 32, AZUL, 10)),
     Paragraph('Sentimiento y causas raíz en comentarios de pacientes<br/>con Gemma 4 ajustado por QLoRA', ps('s', 'S', 17, 23, CELESTE, 34)),
     Paragraph('Inteligencia Artificial II · 2026', ps('c', 'S', 12, 17, black, 4)),
     Paragraph('Licenciatura en Ciencias de la Computación', ps('m', 'S', 12, 17, black, 14)),
     Paragraph('Alumno: Julián Ignacio Fernández · Legajo: 14328', ps('a', 'SB', 12, 17, black, 4)),
     Paragraph('Profesores: Rodrigo Gonzalez, PhD. · Luciano Robino', ps('p', 'S', 11, 15, black, 0)),
     Spacer(1, 130)]
num = sub = 0
for i, e in enumerate(raiz):
    sig = raiz[i + 1].tag if i + 1 < len(raiz) else ''
    if e.tag == 'paragraph':
        x = inline(e)
        if e.get('heading') == '2':
            num += 1; sub = 0; x = f'{num}. {x}'
        elif e.get('heading') == '3':
            sub += 1; x = f'{num}.{sub}. {x}'
        if e.get('formula'): H.append(Paragraph(x, centro)); continue
        if e.get('resumen'):   # después del resumen va el índice, y el cuerpo empieza en página nueva
            toc = TableOfContents(dotsMinLevel=0, tableStyle=[('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 1), ('BOTTOMPADDING', (0, 0), (-1, -1), 1), ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0)], levelStyles=[
                PS('t0', fontName='SB', fontSize=9.5, leading=11.2, leftIndent=0, firstLineIndent=0, spaceBefore=1.5),
                PS('t1', fontName='S', fontSize=9, leading=10.1, leftIndent=16, firstLineIndent=0)])
            H += [Paragraph(x, resumen), PageBreak(), Paragraph('Índice', PS('idx', parent=h2)), toc, PageBreak()]
            continue
        if e.get('heading'):
            H.append(Paragraph(x, PS('h2n', parent=h2, keepWithNext=0) if sig == 'table' and e.get('heading') == '2'
                               else h2 if e.get('heading') == '2' else h3))
        else:
            H.append(Paragraph(x, intro if sig in ('table', 'list') else base))
    elif e.tag == 'list':
        o = e.get('kind') == 'ordered'
        x0 = H.pop() if getattr(H[-1], 'style', None) is intro else None
        L = ListFlowable([ListItem(Paragraph(inline(x.find('paragraph')), item)) for x in e], bulletType='1' if o else 'bullet',
                         start=None if o else '•', bulletFormat='%s.' if o else None, bulletFontName='S',
                         bulletFontSize=10 if o else 9, leftIndent=18 if o else 14, spaceAfter=5)
        H.append(KeepTogether([x0, L]) if x0 else L)
    elif e.tag == 'table':
        tb = tabla(e)
        if getattr(H[-1], 'style', None) is intro:
            if isinstance(tb, KeepTogether):
                H[-1] = KeepTogether([H[-1]] + tb._content)
            else:   # tabla larga: el párrafo que la presenta necesita lugar para él y unas filas; la tabla se parte
                H[-1] = Paragraph(H[-1].text, base)
                H[-1:] = [CondPageBreak(120), H[-1], tb]
        else:
            H.append(tb)
    elif e.tag == 'figure':
        H.append(figura(e))
    elif e.tag == 'embed':
        H += [{'flujo': flujo, 'causas': causas}[e.get('name')](), Spacer(1, 4)]
    elif e.tag == 'ig':
        H += [ejemplo_ig(), Paragraph(inline(e), epigrafe)]
    elif e.tag == 'pagebreak':
        from reportlab.platypus import PageBreak
        H.append(PageBreak())


# Un título nunca queda solo al pie de página: se agrupa con lo que le sigue (y con el subtítulo, si viene).
def es_titulo(f):
    return isinstance(f, Paragraph) and f.style.name in ('h2', 'h2n', 'h3')


import io
_cv = Canvas(io.BytesIO())


def plano(fs):
    """Aplana KeepTogether anidados (reportlab los mide mal y fuerza saltos de página)."""
    return [y for f in fs for y in (plano(f._content) if isinstance(f, KeepTogether) else [f])]


agrupado, k = [], 0
while k < len(H):
    if es_titulo(H[k]):
        j = k
        while j < len(H) and es_titulo(H[j]):
            j += 1
        # KeepTogether anidados fuerzan saltos de página: se aplanan
        if j < len(H) and isinstance(H[j], CondPageBreak):   # tabla larga anunciada: el salto va antes del título
            agrupado.append(H.pop(j))
        partes = plano(H[k:j + 1])
        alto = sum(x.wrapOn(_cv, W, 717)[1] for x in partes)
        if alto < 170:
            agrupado.append(KeepTogether(partes))
        else:   # título + bloque grande: se exige lugar para el título y unas líneas, y el bloque fluye
            agrupado += [CondPageBreak(140)] + partes
        k = j + 1
    else:
        agrupado.append(H[k]); k += 1
H = agrupado


class C(Canvas):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.pags = []

    def showPage(self):
        self.pags.append(dict(self.__dict__)); self._startPage()

    def save(self):
        for p in self.pags:
            self.__dict__.update(p); self.setFillColor(PIE); self.setFont('S', 8.5)
            self.drawRightString(ML + W, 33.4, f'Pág. {self._pageNumber} de {len(self.pags)}'); super().showPage()
        super().save()


def marco(c, d):
    c.drawImage(str(LOGO), ML, 786.6, 195.6, 42.07)
    c.setFont('S', 10); c.drawRightString(ML + W, 809.3, 'Inteligencia Artificial II'); c.drawRightString(ML + W, 797.1, '2026')
    c.setLineWidth(.6); c.line(ML, 782.4, ML + W, 782.4)
    c.setStrokeColor(CELESTE); c.setLineWidth(1); c.line(ML, 43.9, ML + W, 43.9)
    c.setFillColor(PIE); c.setFont('S', 8.5); c.drawString(ML, 33.4, 'PROFESORES: Rodrigo Gonzalez, PhD.'); c.drawString(ML, 22.7, 'Luciano Robino')


class Doc(BaseDocTemplate):
    def afterFlowable(self, f):   # cada título numerado entra al índice con su página
        if isinstance(f, Paragraph) and f.style.name in ('h2', 'h2n', 'h3'):
            self.notify('TOCEntry', (0 if f.style.name != 'h3' else 1, f.getPlainText(), self.page))


doc = Doc(str(AQUI / 'INFORME_IA2_Fernandez_Gemma.pdf'), pagesize=A4, title='Informe final - Inteligencia Artificial II',
                      author='Julián Ignacio Fernández')
doc.addPageTemplates(PageTemplate(frames=[Frame(ML, 54, W, 717, 0, 0, 0, 0)], onPage=marco))
doc.multiBuild(H, canvasmaker=C)
print('PDF:', AQUI / 'INFORME_IA2_Fernandez_Gemma.pdf')
