from pathlib import Path
import subprocess,json
from docx import Document
import pdfplumber
root=Path('council-transcripts/evidence');root.mkdir(parents=True,exist_ok=True)
for key,path in [('new',Path.home()/'Downloads/НИР_Детекция_промпт-инъекций.docx'),('previous',Path.home()/'Desktop/УИР.docx'),('template',Path('report/requirements/Titulny_list_osen_2026.docx'))]:
 d=Document(path); lines=[]
 for i,p in enumerate(d.paragraphs):
  if p.text: lines.append(f'P{i} [{p.style.name}] {p.text}')
 for i,t in enumerate(d.tables):
  lines.append(f'TABLE {i}')
  lines.extend(' | '.join(c.text for c in r.cells) for r in t.rows)
 (root/f'{key}.txt').write_text('\n'.join(lines),encoding='utf8')
 (root/f'{key}-sections.json').write_text(json.dumps([{'width':s.page_width.mm,'height':s.page_height.mm,'left':s.left_margin.mm,'right':s.right_margin.mm,'top':s.top_margin.mm,'bottom':s.bottom_margin.mm} for s in d.sections],ensure_ascii=False,indent=2),encoding='utf8')
with pdfplumber.open('report/requirements/NIR_instruktsia_osen_2026.pdf') as pdf:
 (root/'requirements.txt').write_text('\n'.join(f'PAGE {i+1}\n{p.extract_text()}' for i,p in enumerate(pdf.pages)),encoding='utf8')
paths=subprocess.check_output(['git','-c','core.quotepath=false','log','--all','--name-only','--format=','--','*.md'],encoding='utf8').splitlines()
paths=sorted(set(p for p in paths if p))
(root/'historical-md-index.txt').write_text('\n'.join(paths),encoding='utf8')
for p in paths:
 if any(s in p for s in ['requirements','report/sections','audit.md','protocol','round3_findings','horizon_training/README','horizon_control/README','model-comparison','synthetic-scale','покрытие','рабочий_отч']):
  rev=subprocess.check_output(['git','log','--all','-1','--format=%H','--',p],encoding='utf8').strip()
  try: content=subprocess.check_output(['git','show',f'{rev}:{p}'],stderr=subprocess.DEVNULL).decode('utf8')
  except subprocess.CalledProcessError: continue
  (root/('git-'+p.replace('/','__'))).write_text(f'SOURCE {rev}:{p}\n'+content,encoding='utf8')
