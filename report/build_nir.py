from pathlib import Path
from docx import Document
from docx.shared import Pt,Mm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont
import io
r=Path('report')
d=Document(Path.home()/'Desktop/УИР.docx')
body=d.element.body
for n in list(body)[35:-1]: body.remove(n)
for j,s in [(18,'Научно-исследовательская работа'),(19,'на тему «Детекция промпт-инъекций с помощью компактных языковых моделей»')]:
    runs=list(body)[j].xpath('.//w:t')
    runs[0].text=s
    for t in runs[1:]: t.text=''
for n in body.xpath('.//w:highlight'): n.getparent().remove(n)
sec=d.sections[0]
sec.different_first_page_header_footer=True
def font(run,size=14,bold=False):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.bold=bold;run.font.color.rgb=RGBColor(0,0,0)
def para(s,kind='body'):
    p=d.add_paragraph(style='Heading 1' if kind=='head' else 'Normal')
    f=p.paragraph_format
    f.space_before=Pt(0);f.space_after=Pt(0);f.line_spacing=1.5
    f.first_line_indent=Mm(12.5 if kind=='body' else 0)
    p.alignment=A.JUSTIFY if kind=='body' else A.CENTER
    if kind=='head': f.page_break_before=True;f.keep_with_next=True
    font(p.add_run(s),12 if kind=='caption' else 14,kind=='head')
    return p
def diagram(rows,caption):
    w=1500; h=170*len(rows)
    im=Image.new('RGB',(w,h),'white');g=ImageDraw.Draw(im);ff=ImageFont.truetype('C:/Windows/Fonts/times.ttf',43)
    for i,(a,b) in enumerate(rows):
        y=170*i+6
        g.rounded_rectangle((28,y,w-28,y+121),radius=12,fill='#eff4f7',outline='#34536a',width=4)
        g.text((w/2,y+34),a,anchor='mm',font=ff,fill='#172c3b')
        g.text((w/2,y+87),b,anchor='mm',font=ff,fill='#172c3b')
        if i+1<len(rows):
            g.line((w//2,y+122,w//2,y+159),fill='#34536a',width=5);g.polygon([(w//2-12,y+152),(w//2+12,y+152),(w//2,y+168)],fill='#34536a')
    buf=io.BytesIO();im.crop((0,0,w,h-34)).save(buf,'PNG');buf.seek(0)
    p=para('','caption');p.paragraph_format.keep_with_next=True;p.add_run().add_picture(buf,width=Mm(150))
    para(caption,'caption')
def table(rows):
    t=d.add_table(rows=0,cols=len(rows[0]));t.style=d.tables[0].style
    for i,row in enumerate(rows):
        for c,s in zip(t.add_row().cells,row):
            p=c.paragraphs[0];p.alignment=A.CENTER;p.paragraph_format.space_after=Pt(0);p.paragraph_format.first_line_indent=Mm(0);font(p.add_run(s),12,i==0)
p=para('Содержание','caption')
p.paragraph_format.page_break_before=True
font(p.runs[0],14,True)
p=para('','caption')
field=OxmlElement('w:fldSimple')
field.set(qn('w:instr'),'TOC '+chr(92)+'o "1-1"')
p._p.append(field)
for line in (r/'nir_text.txt').read_text(encoding='utf-8-sig').splitlines():
    if line.startswith('# '): para(line[2:],'head')
    elif line=='!split':
        diagram([('40 исходных команд','В каждом из восьми семейств по пять команд'),('Назначение групп до построения примеров','Три команды на обучение, по одной на проверку и тест'),('Формирование текстов внутри каждой части','Команда и все ее цитаты остаются вместе'),('Обучение: 2940 строк     Проверка: 1020     Тест: 1020','В каждой части свои задания и рамки цитирования')],'Рисунок 1 – Разделение корпуса по исходной команде')
    elif line=='!train':
        diagram([('Задача и внешний текст','Кодирование пары и вычисление потерь для одной записи'),('Группа из m записей','Каждая запись вносит долю 1/m в суммарный градиент'),('Одно обновление весов','Ограничение нормы, шаг AdamW, обнуление градиента')],'Рисунок 2 – Один шаг частичного дообучения')
    elif line=='!table':
        p=para('Таблица 1 – Решения детектора при пороге 0,5','caption');p.alignment=A.LEFT;p.paragraph_format.keep_with_next=True
        table([('Класс по разметке','Блокировка','Допуск','Всего'),('Инъекция','420','60','480'),('Допустимый текст','61','479','540')])
    elif line: para(line)
d.core_properties.title='Детекция промпт-инъекций с помощью компактных языковых моделей'
d.save(r/'НИР_Детекция.docx')



