"""Удалить недостижимые части, сохранив содержимое слайдов."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

root = Path(r'C:\Users\arutg\Desktop\МИФИ\НИР Осень')
qa = root / 'report/qa/презентация'
source = root / 'report/НИР_текущий_доклад.pptx'
unpacked = qa / 'cleaned_package'
unpacked.mkdir(exist_ok=False)
with ZipFile(source) as archive:
    archive.extractall(unpacked)

result = subprocess.run([
    str(root / '.venv/Scripts/python.exe'),
    r'C:\Users\arutg\.codex\skills\pptx\scripts\clean.py',
    str(unpacked),
], capture_output=True, text=True, encoding='utf-8', check=True)
(qa / 'validation/cleanup.txt').write_text(result.stdout, encoding='utf-8')
print(result.stdout)

with ZipFile(qa / 'cleaned.pptx', 'w', ZIP_DEFLATED) as archive:
    for file in unpacked.rglob('*'):
        if file.is_file():
            archive.write(file, file.relative_to(unpacked).as_posix())
(qa / 'cleaned.pptx').replace(source)