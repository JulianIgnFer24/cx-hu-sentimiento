"""Genera el PDF del anteproyecto con Gemma 4 (formato de los TP de la Facultad) desde contenido.xml."""
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle as PS
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, ListFlowable, ListItem, PageTemplate,
                                Paragraph, Table, Flowable, Spacer)
AQUI = Path(__file__).parent
D = '/usr/share/fonts/truetype/liberation/Liberation'
for n, f in dict(S='Sans-Regular', SB='Sans-Bold', SI='Sans-Italic', SBI='Sans-BoldItalic', M='Mono-Regular').items():
    pdfmetrics.registerFont(TTFont(n, f'{D}{f}.ttf'))
pdfmetrics.registerFontFamily('S', normal='S', bold='SB', italic='SI', boldItalic='SBI')
AZUL, CELESTE, FONDO, GRIS, PIE = map(HexColor, ('#1F487C', '#0070C0', '#EEF3F9', '#A6A6A6', '#595959'))
ML, W = 56.69, 481.89
base = PS('b', fontName='S', fontSize=10, leading=13.5, alignment=4, spaceAfter=6)
h2 = PS('h2', fontName='SB', fontSize=15, leading=19, textColor=AZUL, spaceBefore=10, spaceAfter=5, keepWithNext=1)
h3 = PS('h3', fontName='S', fontSize=12.5, leading=16, textColor=CELESTE, spaceBefore=6, spaceAfter=4, keepWithNext=1)
intro = PS('i', parent=base, keepWithNext=1)
item = PS('li', parent=base, spaceAfter=3)
celda = PS('c', fontName='S', fontSize=8, leading=10)
cab = PS('ch', fontName='SB', fontSize=7.8, leading=9.5, textColor=white, alignment=1)
centro = PS('ct', parent=base, alignment=1, spaceAfter=8, spaceBefore=2)

def inline(p):
    out = ''
    for t in p:
        if t.tag != 'text':
            continue
        def rec(e):
            s = escape(e.text or '') + ''.join(rec(c) + escape(c.tail or '') for c in e)
            return {'bold': f'<b>{s}</b>', 'italic': f'<i>{s}</i>', 'code': f'<font name="M">{s}</font>',
                    'link': f'<a href="{escape(e.get("href", ""))}" color="#0070C0">{s}</a>'}.get(e.tag, s)
        out += rec(t)
    for a, b in {'ᵢ': '<sub rise=2 size=7>i</sub>', '₀': '<sub rise=3 size=7>0</sub>', '¹': '<super rise=4 size=7>1</super>'}.items():
        out = out.replace(a, b)
    for a, b in (('⁵', '5'), ('⁴', '4')):
        out = out.replace('10⁻' + a, f'10<super rise=4 size=7>-{b}</super>')
    return out.replace(' %', ' %')

class Diagrama(Flowable):
    """Sistema propuesto: entrenamiento (fila 1) y uso (filas 2 a 4), en vectores."""
    BW, BH, GY = 138, 38, 22
    CAJAS = {('t', 0): ('Tweets de Cardiff', '1.839 entrenamiento', '324 validación'),
             ('t', 1): ('Genético + QLoRA', '8 hiperparámetros', 'fitness: F1 en validación'),
             ('t', 2): ('Adaptador LoRA', 'matrices chicas que', 'se suman a Gemma'),
             ('m', 0): ('Comentario', 'texto en español', ''),
             ('m', 1): ('Gemma 4 E4B', 'modelo base en 4 bits', 'solo texto'),
             ('m', 2): ('Sentimiento', 'logits de 3 tokens', 'NEG, NEU o POS'),
             ('x', 0): ('Taxonomía de causas', 'temas neutros', 'que crece con el uso'),
             ('x', 1): ('Menciones en JSON', 'causa, polaridad', 'y evidencia literal'),
             ('x', 2): ('Integrated Gradients', 'aporte estimado de cada', 'palabra a la clase elegida'),
             ('v', 1): ('Validaciones', 'evidencia literal, esquema', 'nombre sin valoración'),
             ('v', 2): ('Fusión por similitud', 'parecida: se fusiona', 'distinta: causa nueva')}
    def wrap(self, *_):
        self.width, self.height = W, 4 * self.BH + 3 * self.GY + 34
        return self.width, self.height
    def xc(self, col):
        g = (W - 3 * self.BW) / 2
        return self.BW / 2 + col * (self.BW + g)
    def yc(self, fila):
        return self.height - self.BH / 2 - 'tmxv'.index(fila) * (self.BH + self.GY)
    def flecha(self, x1, y1, x2, y2):
        c = self.canv; c.setStrokeColor(AZUL); c.setFillColor(AZUL); c.setLineWidth(.8); c.line(x1, y1, x2, y2)
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1); p = c.beginPath(); p.moveTo(x2, y2)
        p.lineTo(x2 - 5 * dx - 2.5 * dy, y2 - 5 * dy - 2.5 * dx); p.lineTo(x2 - 5 * dx + 2.5 * dy, y2 - 5 * dy + 2.5 * dx); p.close(); c.drawPath(p, 0, 1)
    def h(self, fila, c1, c2):
        self.flecha(self.xc(c1) + self.BW / 2, self.yc(fila), self.xc(c2) - self.BW / 2, self.yc(fila))
    def v(self, col, f1, f2):
        self.flecha(self.xc(col), self.yc(f1) - self.BH / 2, self.xc(col), self.yc(f2) + self.BH / 2)
    def etiqueta(self, x, y, s, centro=True):
        c = self.canv; c.setFillColor(PIE); c.setFont('S', 7.4)
        (c.drawCentredString if centro else c.drawString)(x, y, s)
    def draw(self):
        c, bw, bh = self.canv, self.BW, self.BH
        for (fila, col), lineas in self.CAJAS.items():
            fuerte = (fila, col) == ('m', 1); x, y = self.xc(col) - bw / 2, self.yc(fila) - bh / 2
            c.setFillColor(AZUL if fuerte else white); c.setStrokeColor(AZUL if fuerte else GRIS); c.setLineWidth(.6)
            c.roundRect(x, y, bw, bh, 3, 1, 1)
            lineas = [l for l in lineas if l]
            for i, l in enumerate(lineas):
                c.setFillColor(white if fuerte else black if not i else PIE); c.setFont('SB' if not i else 'S', 8.2 if not i else 7.4)
                c.drawCentredString(x + bw / 2, y + bh / 2 + 4.5 * (len(lineas) - 1) - 9 * i - 2.5, l)
        self.h('t', 0, 1); self.h('t', 1, 2); self.v(2, 't', 'm')
        self.h('m', 0, 1); self.h('m', 1, 2); self.v(2, 'm', 'x'); self.v(1, 'm', 'x')
        self.v(1, 'x', 'v'); self.h('v', 1, 2); self.h('x', 0, 1)
        yb = self.yc('v') - bh / 2 - 12; c.setStrokeColor(AZUL); c.setLineWidth(.8)
        c.line(self.xc(2), self.yc('v') - bh / 2, self.xc(2), yb); c.line(self.xc(2), yb, self.xc(0), yb)
        self.flecha(self.xc(0), yb, self.xc(0), self.yc('x') - bh / 2)
        gap = (self.xc(1) + self.xc(2)) / 2
        self.etiqueta(gap, self.yc('m') + bh / 2 + 6, 'con adaptador')
        self.etiqueta(self.xc(1) + 5, (self.yc('m') + self.yc('x')) / 2 - 2.5, 'sin adaptador', False)
        self.etiqueta((self.xc(0) + self.xc(1)) / 2, self.yc('x') + bh / 2 + 6, 'candidatas')
        self.etiqueta(self.xc(1), yb - 10, 'actualiza la taxonomía')

ANCHOS = {'Partición': (.17, .1, .25, .48), 'Gen': (.3, .3, .4), 'Riesgo': (.3, .3, .4)}
def tabla(t):
    filas = [[Paragraph(inline(c.find('paragraph')), cab if not i else celda) for c in r] for i, r in enumerate(t)]
    k = ''.join(t[0][0].itertext())
    tb = Table(filas, [W * a for a in ANCHOS[k]], repeatRows=1, spaceBefore=2, spaceAfter=9)
    tb.setStyle([('GRID', (0, 0), (-1, -1), .4, GRIS), ('BACKGROUND', (0, 0), (-1, 0), AZUL), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                 ('VALIGN', (0, 0), (-1, 0), 'MIDDLE'), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, FONDO]),
                 ('LEFTPADDING', (0, 0), (-1, -1), 3.5), ('RIGHTPADDING', (0, 0), (-1, -1), 3.5),
                 ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)])
    return KeepTogether([tb])

raiz = list(ET.parse(AQUI / 'contenido.xml').getroot())
ps = lambda n, f, s, l, c, a: PS(n, fontName=f, fontSize=s, leading=l, textColor=c, alignment=1, spaceAfter=a)
H = [Paragraph('Anteproyecto de Proyecto Final', ps('t', 'SB', 20, 25, AZUL, 1)),
     Paragraph('Sentimiento y causas raíz en comentarios de pacientes<br/>con Gemma 4 ajustado por QLoRA', ps('s', 'S', 15, 20, CELESTE, 3)),
     Paragraph('Licenciatura en Ciencias de la Computación', ps('m', 'S', 11, 15, black, 3)),
     Paragraph('Alumno: Julián Ignacio Fernández · Legajo: 14328', ps('a', 'SB', 10.5, 14, black, 8))]
num = 0
for i, e in enumerate(raiz):
    sig = raiz[i + 1].tag if i + 1 < len(raiz) else ''
    if e.tag == 'paragraph':
        x = inline(e)
        if e.get('heading') == '2':
            num += 1; x = f'{num}. {x}'
        if e.get('formula'): H.append(Paragraph(x, centro)); continue
        if e.get('heading'): H.append(Paragraph(x, PS('h2n', parent=h2, keepWithNext=0) if sig == 'table' and e.get('heading') == '2' else h2 if e.get('heading') == '2' else h3))
        else: H.append(Paragraph(x, intro if sig in ('table', 'list') else base))
    elif e.tag == 'list':
        o = e.get('kind') == 'ordered'
        if x0 := (H[-1] if getattr(H[-1], 'style', None) is intro else None): H.pop()
        L = (ListFlowable([ListItem(Paragraph(inline(x.find('paragraph')), item)) for x in e], bulletType='1' if o else 'bullet',
                 start=None if o else '•', bulletFormat='%s.' if o else None, bulletFontName='S', bulletFontSize=10 if o else 9,
                 leftIndent=18 if o else 14, spaceAfter=5))
        H.append(KeepTogether([x0, L]) if x0 else L)
    elif e.tag == 'table': H.append(tabla(e))
    elif e.tag == 'embed': H += [Diagrama(), Spacer(1, 8)]

class C(Canvas):
    def __init__(self, *a, **k): super().__init__(*a, **k); self.pags = []
    def showPage(self): self.pags.append(dict(self.__dict__)); self._startPage()
    def save(self):
        for p in self.pags:
            self.__dict__.update(p); self.setFillColor(PIE); self.setFont('S', 8.5)
            self.drawRightString(ML + W, 33.4, f'Pág. {self._pageNumber} de {len(self.pags)}'); super().showPage()
        super().save()
def marco(c, d):
    c.drawImage(str(AQUI / 'logo_uncuyo_fi.png'), ML, 786.6, 195.6, 42.07)
    c.setFont('S', 10); c.drawRightString(ML + W, 809.3, 'Inteligencia Artificial II'); c.drawRightString(ML + W, 797.1, '2026')
    c.setLineWidth(.6); c.line(ML, 782.4, ML + W, 782.4)
    c.setStrokeColor(CELESTE); c.setLineWidth(1); c.line(ML, 43.9, ML + W, 43.9)
    c.setFillColor(PIE); c.setFont('S', 8.5); c.drawString(ML, 33.4, 'PROFESORES: Rodrigo Gonzalez, PhD.'); c.drawString(ML, 22.7, 'Luciano Robino')
doc = BaseDocTemplate(str(AQUI / 'ANTEPROYECTO_IA2_Fernandez_Gemma.pdf'), pagesize=A4, title='Anteproyecto - Inteligencia Artificial II', author='Julián Ignacio Fernández')
doc.addPageTemplates(PageTemplate(frames=[Frame(ML, 54, W, 717, 0, 0, 0, 0)], onPage=marco))
doc.build(H, canvasmaker=C)
