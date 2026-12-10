import io
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib import colors
from xml.sax.saxutils import escape
pdfmetrics.registerFont(UnicodeCIDFont('MSung-Light', 'UniCNS-UCS2-H'))
pdfmetrics.getFont('MSung-Light').encoding.name='UniCNS-UCS2-H'
from reportlab.pdfbase.ttfonts import TTFont
import os
fontpath=os.environ.get('HEARTSENSE_FONT','/usr/share/fonts/truetype/arphic/uming.ttc')
if os.path.exists(fontpath):
    pdfmetrics.registerFont(TTFont('HSFont',fontpath,subfontIndex=0))
else: pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
style=ParagraphStyle('body',fontName='HSFont' if os.path.exists(fontpath) else 'STSong-Light',fontSize=11,leading=19,wordWrap='CJK',spaceAfter=8)
head=ParagraphStyle('head',parent=style,fontSize=20,leading=28,textColor=colors.HexColor('#16465A'))
def make_pdf(pages):
    out=io.BytesIO(); story=[]
    for i,(title,lines) in enumerate(pages):
        if i:story.append(PageBreak())
        story.append(Paragraph(escape(title),head))
        for line in lines:story.append(Paragraph(escape(str(line)),style))
    SimpleDocTemplate(out,pagesize=(595,842),rightMargin=48,leftMargin=48,topMargin=48,bottomMargin=48).build(story)
    return out.getvalue()
