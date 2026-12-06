"""Genera el PDF del anteproyecto (formato de los TP de la Facultad) desde contenido.xml."""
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
    for k in ('NEG', 'NEU', 'POS'):
        out = out.replace('z_' + k, f'z<sub rise=2 size=6.5>{k}</sub>')
    return out.replace(' %', ' %')

class Diagrama(Flowable):
    """Los cinco bloques del sistema y el módulo complementario, en vectores."""
    FILAS = [('1. Datos', [('Tweets', 'en español, con', '3 clases'), ('Preproceso', 'menciones, URLs,', 'emojis, hashtags'),
              ('Tokenización', 'SentencePiece,', 'hasta 128 tokens'), ('Particiones', 'train, validation', 'y test')], ()),
             ('2. Búsqueda genética', [('Población', '12 genomas de', '8 hiperparámetros'), ('Fine-tuning', 'RoBERTuito en', 'train, 2 semillas'),
              ('Fitness', 'F1 macro en', 'validation'), ('Operadores', 'torneo, elitismo,', 'cruce y mutación')], (1,)),
             ('3. Selección y evaluación', [('Reselección', '3 mejores genomas,', 'semillas nuevas'), ('Modelos finales', 'elegido y referencia,', '5 semillas'),
              ('Evaluación', 'en test, una vez por', 'configuración'), ('Comparación', 'líneas base y', 'análisis de errores')], ()),
             ('4. Uso del modelo', [('Comentario nuevo', 'mismo preproceso', 'y tokenización'), ('RoBERTuito', '12 capas, vector', 'del primer token'),
              ('Clasificador', 'densa, tanh, salida', 'lineal y softmax'), ('Sentimiento', 'negativo, neutro', 'o positivo')], (1, 2)),
             ('5. Explicabilidad', [('Qué se explica', 'diferencia de logits', 'entre dos clases'), ('Integrated Gradients', 'desde <mask>, con', 'control de error'),
              ('Explicación', 'palabras a favor', 'y en contra'), ('Fidelidad', 'borrado, SHAP y', 'estabilidad')], (1,))]
    def wrap(self, *_):
        self.width, self.height = W, 5 * 51 + 12 + 5 * 7 + 31
        return self.width, self.height
    def flecha(self, x1, y1, x2, y2):
        c = self.canv; c.setStrokeColor(AZUL); c.setFillColor(AZUL); c.setLineWidth(.8); c.line(x1, y1, x2, y2)
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1); p = c.beginPath(); p.moveTo(x2, y2)
        p.lineTo(x2 - 5 * dx - 2.5 * dy, y2 - 5 * dy - 2.5 * dx); p.lineTo(x2 - 5 * dx + 2.5 * dy, y2 - 5 * dy + 2.5 * dx); p.close(); c.drawPath(p, 0, 1)
    def caja(self, x, y, w, lineas, fuerte=False, guion=False):
        c = self.canv; c.setFillColor(AZUL if fuerte else white); c.setStrokeColor(AZUL if fuerte else GRIS); c.setLineWidth(.6)
        if guion: c.setDash(3, 2)
        c.rect(x, y, w, 31, 1, 1); c.setDash()
        for i, l in enumerate(lineas):
            c.setFillColor(white if fuerte else black if not i else PIE); c.setFont('SB' if not i else 'S', 8.2 if not i else 7.6)
            c.drawCentredString(x + w / 2, y + 22 - 8.6 * i, l)
    def draw(self):
        c, y = self.canv, self.height; bw, gap = 103, 18.5
        for n, (tit, cajas, fuertes) in enumerate(self.FILAS):
            h = 51 + (12 if n == 1 else 0); c.setFillColor(FONDO); c.rect(0, y - h, W, h, 0, 1)
            c.setFillColor(AZUL); c.setFont('SB', 9); c.drawString(7, y - 11, tit)
            by = y - 47; xs = [7 + i * (bw + gap) for i in range(4)]
            for i, b in enumerate(cajas):
                self.caja(xs[i], by, bw, b, i in fuertes)
                if i: self.flecha(xs[i - 1] + bw, by + 15.5, xs[i], by + 15.5)
            if n == 1:
                a, b = xs[0] + bw / 2, xs[3] + bw / 2; c.setStrokeColor(AZUL); c.line(b, by, b, by - 11); c.line(b, by - 11, a, by - 11)
                self.flecha(a, by - 11, a, by); c.setFillColor(PIE); c.setFont('S', 8); c.drawCentredString(W / 2, by - 9, 'nueva generación, hasta 8')
            y -= h; self.flecha(W / 2, y, W / 2, y - 7); y -= 7
        self.caja(W / 2 - 175, y - 31, 350, ('Complementario: temas por polaridad', 'Fragmentos con Integrated Gradients, embeddings e5 y clustering',
                                            'con UMAP y HDBSCAN, no supervisado'), guion=True)

ANCHOS = {'Partición': (.15, .12, .13, .6), 'Hiperparámetro': (.4, .6), 'Comparación': (.5, .5), 'Prueba': (.2, .37, .43),
          'Etapa': (.08, .58, .34), 'Riesgo': (.42, .58)}
def tabla(t):
    filas = [[Paragraph(inline(c.find('paragraph')), cab if not i else celda) for c in r] for i, r in enumerate(t)]
    k = ''.join(t[0][0].itertext())
    tb = Table(filas, [W * a for a in ANCHOS[k]], repeatRows=1, spaceBefore=2, spaceAfter=9)
    tb.setStyle([('GRID', (0, 0), (-1, -1), .4, GRIS), ('BACKGROUND', (0, 0), (-1, 0), AZUL), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                 ('VALIGN', (0, 0), (-1, 0), 'MIDDLE'), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, FONDO]),
                 ('LEFTPADDING', (0, 0), (-1, -1), 3.5), ('RIGHTPADDING', (0, 0), (-1, -1), 3.5),
                 ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)])
    return tb if k == 'Etapa' else KeepTogether([tb])

raiz = list(ET.parse(AQUI / 'contenido.xml').getroot())
ps = lambda n, f, s, l, c, a: PS(n, fontName=f, fontSize=s, leading=l, textColor=c, alignment=1, spaceAfter=a)
H = [Paragraph('Anteproyecto de Proyecto Final', ps('t', 'SB', 20, 25, AZUL, 1)),
     Paragraph('Clasificación de sentimiento en comentarios de pacientes<br/>con RoBERTuito y búsqueda genética de hiperparámetros', ps('s', 'S', 15, 20, CELESTE, 3)),
     Paragraph('Licenciatura en Ciencias de la Computación', ps('m', 'S', 11, 15, black, 3)),
     Paragraph('Alumno: Julián Ignacio Fernández · Legajo: [completar]', ps('a', 'SB', 10.5, 14, black, 2)),
     Paragraph(inline(raiz[5]), ps('r', 'S', 10, 13.5, black, 6))]
assert ''.join(raiz[5].itertext()).startswith('Repositorio')
for i, e in enumerate(raiz[6:], 6):
    sig = raiz[i + 1].tag if i + 1 < len(raiz) else ''
    if e.tag == 'paragraph':
        x = inline(e)
        if e.get('heading'): H.append(Paragraph(x, PS('h2n', parent=h2, keepWithNext=0) if sig == 'table' and e.get('heading') == '2' else h2 if e.get('heading') == '2' else h3))
        elif x.startswith('IG<sub'): H.append(Paragraph(x, centro))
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
    c.setFillColor(PIE); c.setFont('S', 8.5); c.drawString(ML, 33.4, 'PROFESORES: Rodrigo Gonzalez, PhD.'); c.drawString(ML, 22.7, 'Jorge Guerra, PhD.')
doc = BaseDocTemplate(str(AQUI / 'ANTEPROYECTO_IA2_Fernandez.pdf'), pagesize=A4, title='Anteproyecto - Inteligencia Artificial II', author='Julián Ignacio Fernández')
doc.addPageTemplates(PageTemplate(frames=[Frame(ML, 54, W, 717, 0, 0, 0, 0)], onPage=marco))
doc.build(H, canvasmaker=C)
