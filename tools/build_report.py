"""Informe de revisión: fuentes reales y estados explícitos, sin capturas simuladas."""
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.platypus import Image as ReportImage
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.graphics import renderPDF, renderSVG

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
fontdir=Path('C:/Windows/Fonts')
if (fontdir/'times.ttf').exists():
    pdfmetrics.registerFont(TTFont('ReportTimes',str(fontdir/'times.ttf')))
    pdfmetrics.registerFont(TTFont('ReportTimesBold',str(fontdir/'timesbd.ttf')))
else:
    # ReportLab incluye las fuentes Times de base para otros sistemas.
    pass
FONT='ReportTimes' if (fontdir/'times.ttf').exists() else 'Times-Roman'
BOLD='ReportTimesBold' if FONT=='ReportTimes' else 'Times-Bold'
pdfmetrics.registerFontFamily(FONT,normal=FONT,bold=BOLD,italic=FONT,boldItalic=BOLD)
NAVY=colors.HexColor('#19354B');TEAL=colors.HexColor('#0F766E')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyReport',fontName=FONT,fontSize=11.5,leading=14.5,
                          spaceAfter=7,alignment=TA_LEFT,allowWidows=0,allowOrphans=0))
styles.add(ParagraphStyle(name='ReportTitle',fontName=BOLD,fontSize=17,leading=20,
                          spaceAfter=12,textColor=NAVY))
styles.add(ParagraphStyle(name='ReportSub',fontName=BOLD,fontSize=12.2,leading=15,
                          spaceBefore=5,spaceAfter=6,textColor=NAVY,keepWithNext=True))
styles.add(ParagraphStyle(name='ReportCell',fontName=FONT,fontSize=9.1,leading=11))
styles.add(ParagraphStyle(name='ReportRef',fontName=FONT,fontSize=10.5,leading=13,spaceAfter=7))

def para(s,style='BodyReport'):
    t=escape(str(s))
    t=re.sub(r'https://[^\s<>]+',lambda m:'<link href="'+m.group(0)+'" color="#0F766E">'+m.group(0)+'</link>',t)
    return Paragraph(t,styles[style])

def table(rows,widths=None,small=False):
    cells=[[para(v,'ReportCell') for v in row] for row in rows]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DFE8EE')),
        ('LINEBELOW',(0,0),(-1,0),.7,NAVY),
        ('GRID',(0,0),(-1,-1),.3,colors.HexColor('#D3DCE2')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6F8FA')])]))
    return t

def architecture():
    d=Drawing(468,252)
    def box(x,y,w,label,fill='#EDF5F4'):
        d.add(Rect(x,y,w,26,rx=4,ry=4,fillColor=colors.HexColor(fill),strokeColor=TEAL,strokeWidth=.7))
        d.add(String(x+w/2,y+9,label,textAnchor='middle',fontName=FONT,fontSize=9.5,fillColor=NAVY))
    def arrow(x1,y1,x2,y2,both=False):
        d.add(Line(x1,y1,x2,y2,strokeColor=NAVY,strokeWidth=.8))
        if x1==x2:
            sign=1 if y2>y1 else -1
            d.add(Polygon([x2,y2,x2-3,y2-sign*5,x2+3,y2-sign*5],fillColor=NAVY,strokeColor=NAVY))
            if both:
                d.add(Polygon([x1,y1,x1-3,y1+sign*5,x1+3,y1+sign*5],fillColor=NAVY,strokeColor=NAVY))
        else:
            sign=1 if x2>x1 else -1
            d.add(Polygon([x2,y2,x2-sign*5,y2-3,x2-sign*5,y2+3],fillColor=NAVY,strokeColor=NAVY))
    for y,label in [(222,'Usuario: texto e imagen'),(180,'Streamlit Community Cloud'),
                    (138,'Cloudflare Tunnel'),(96,'Flask y Waitress'),(54,'Agente híbrido')]:
        box(134,y,200,label)
    for a,b in [(222,206),(180,164),(138,122),(96,80)]: arrow(234,a,234,b,True)
    box(350,180,116,'GitHub: fuente',fill='#F0F3F7');arrow(350,193,334,193)
    box(350,96,116,'Métricas sin contenido',fill='#F0F3F7');arrow(334,109,350,109)
    for x,label in [(0,'NLP: TF-IDF y SVM'),(164,'Visión: EfficientNetB0'),(328,'Chatbot y registro')]:
        box(x,0,140,label)
    d.add(Line(70,40,398,40,strokeColor=NAVY,strokeWidth=.8))
    arrow(234,54,234,40,True)
    for x in [70,234,398]:arrow(x,40,x,26,True)
    return d

mt=json.loads((ROOT/'resultados/metricas_texto.json').read_text('utf-8'))
mv=json.loads((ROOT/'resultados/metricas_vision.json').read_text('utf-8'))
def classification(m):
    rows=[['Clase','Precisión','Recall','F1','n']]
    for label in m['etiquetas']:
        v=m['reporte'][label]
        rows.append([label,f"{v['precision']:.3f}",f"{v['recall']:.3f}",f"{v['f1-score']:.3f}",str(int(v['support']))])
    t=table(rows,[190,72,72,72,62])
    t.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
    return t

def blocks(token):
    if token=='EVIDENCE':return ReportImage(str(DOCS/'evidencias/video_145.png'),width=420,height=420*1378/1600)
    if token=='ARCH':return architecture()
    if token=='TEXT_METRICS':return classification(mt)
    if token=='VISION_METRICS':return classification(mv)
    if token=='CONFUSION':
        return table([['Real / pred.','A','H','Q','L','S']]+[[k]+r for k,r in zip(['A','H','Q','L','S'],mv['matriz'])],[128,68,68,68,68,68])
    if token=='API':
        return table([['Ruta','Método','Propósito'],['/health','GET','Proceso accesible; no confirma modelos.'],
                      ['/v1/ready','GET','Carga real de modelos e integridad.'],
                      ['/v1/agent','POST','Inferencia y diálogo coordinados.'],
                      ['/v1/metrics','GET','Ventana de errores y latencias.']],[120,58,290])
    if token=='STATUS':
        return table([['Producto externo','Estado verificado'],['Repositorio GitHub','Publicado: Ricarth2/exploraia-proyecto-final-2026.'],
                      ['URL Streamlit y API','Colab y túneles verificados; Community Cloud pendiente.'],
                      ['Capturas y video','Video real de 389.704 s y fotogramas verificados.'],
                      ['Presentación en Canvas','Bloqueada por fecha; sin carga ni recibo.']],[175,293])
    if token=='TESTS':
        return table([['Verificación','Estado','Alcance'],['Núcleo del agente','17/17','Dobles y conversaciones de regresión.'],
                      ['Chatbot original','18/18','66 turnos guionizados del avance.'],
                      ['Métricas previas','Consistentes','Matrices, predicciones y manifiesto.'],
                      ['Contrato Flask','12/12','Contrato y errores con dobles.'],
                      ['HTTP real','31/31','API pública con SVM y CNN reales.'],
                      ['Recorrido web','Verificado','NLP, imagen, registro, error y cancelación; video.']],[145,75,248])
    if token=='ROADMAP':
        return table([['Prioridad y acción','Criterio de cierre'],
                      ['P0. Community Cloud','Interfaz publicada, secretos y prueba desde URL estable.'],
                      ['P0. Completar entrega','Archivos revisados y recibo Canvas.'],
                      ['P1. Mejorar NLP','Corpus independiente; F1, cobertura y rechazos reportados.'],
                      ['P1. Validar visión','Datos externos y partición por paciente; errores por subgrupo.'],
                      ['P1. Operación persistente','Backend supervisado y URL estable durante revisión.'],
                      ['P2. Calibración y usabilidad','Curvas de calibración, datos fuera de dominio y pruebas de tarea.']],[185,283])
    raise ValueError(token)

def footer(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#CED9E0'));canvas.setLineWidth(.4)
    canvas.line(72,51,540,51)
    canvas.setFont(FONT,8.5);canvas.setFillColor(NAVY)
    canvas.drawString(72,38,'ExploraIA - Informe técnico. Evidencias verificadas al 6 de diciembre de 2026.')
    canvas.drawRightString(540,38,str(doc.page))
    canvas.restoreState()

source=(DOCS/'Informe_Tecnico_Fuente.md').read_text('utf-8')
pages=source.split('<!-- PAGE -->')
story=[]
for i,page in enumerate(pages):
    page=re.sub(r'(?m)^(#{1,2} .+)$',r'\n\n\1\n\n',page)
    for block in re.split(r'\n\s*\n',page.strip()):
        block=block.strip()
        if not block:continue
        if block.startswith('# '):story.append(para(block[2:],'ReportTitle'))
        elif block.startswith('## '):story.append(para(block[3:],'ReportSub'))
        elif re.fullmatch(r'\{\{[A-Z_]+\}\}',block):
            story.append(blocks(block[2:-2]));story.append(Spacer(1,7))
        else:story.append(para(block.replace('\n',' '),'ReportRef' if i==17 else 'BodyReport'))
    if i<len(pages)-1:story.append(PageBreak())
pdf=DOCS/'ExploraIA_Informe_Tecnico_Final.pdf'
doc=SimpleDocTemplate(str(pdf),pagesize=letter,rightMargin=72,leftMargin=72,topMargin=62,bottomMargin=62,
                      title='ExploraIA - Informe técnico final',author='Ricardo Arturo Mc Donald Hernández')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
arch=architecture()
renderPDF.drawToFile(arch,str(DOCS/'ExploraIA_Arquitectura.pdf'))
renderSVG.drawToFile(arch,str(DOCS/'ExploraIA_Arquitectura.svg'))
print(pdf)
