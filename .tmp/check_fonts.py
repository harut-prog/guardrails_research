from pathlib import Path
from zipfile import ZipFile
p=Path(r"report\НИР_презентация_переработанная.pptx")
with ZipFile(p) as z:
    count=0
    for n in z.namelist():
        if n.startswith("ppt/") and n.endswith(".xml"):
            data=z.read(n)
            count += data.count(b'typeface="Inter"')
    print("Inter references:", count)
    print("embedded font files:", [n for n in z.namelist() if n.startswith("ppt/fonts/")])
