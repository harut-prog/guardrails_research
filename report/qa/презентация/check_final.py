"""Зафиксировать проверку финального комплекта доклада."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile

from lxml import etree
from pypdf import PdfReader

ROOT = Path(r"C:\Users\arutg\Desktop\МИФИ\НИР Осень")
QA = ROOT / "report/qa/презентация"
PPTX = ROOT / "report/НИР_текущий_доклад.pptx"
PDF = ROOT / "report/НИР_текущий_доклад.pdf"
SOURCE = ROOT / "report/НИР_сданная_презентация.pptx"
SKILL = Path(r"C:\Users\arutg\.codex\skills\ppt-master")
PYTHON = ROOT / ".venv/Scripts/python.exe"

result = subprocess.run(
    [str(PYTHON), str(SKILL / "scripts/pptx_delivery_check.py"), str(PPTX)],
    capture_output=True,
    text=True,
    encoding="utf-8",
    check=True,
)
(QA / "validation/delivery.json").write_text(result.stdout, encoding="utf-8")

env = dict(os.environ, PYTHONUTF8="1")
validation = subprocess.run(
    [
        str(PYTHON),
        r"C:\Users\arutg\.codex\skills\pptx\scripts\office\validate.py",
        str(PPTX),
        "--original",
        str(SOURCE),
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    env=env,
    check=True,
)
(QA / "validation/anthropic_validation.txt").write_text(
    validation.stdout, encoding="utf-8"
)
ns = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
}
with ZipFile(PPTX) as archive:
    slide_files = [
        name
        for name in archive.namelist()
        if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
    ]
    notes = [
        name
        for name in archive.namelist()
        if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)
    ]
    roots = [etree.fromstring(archive.read(name)) for name in slide_files]
    faces = sorted(
        {
            node.get("typeface")
            for root in roots
            for node in root.xpath("//a:latin|//a:ea|//a:cs", namespaces=ns)
        }
    )
    motions = sum(
        len(root.xpath("//p:timing|//p:transition", namespaces=ns)) for root in roots
    )
    texts = [" ".join(root.xpath("//a:t/text()", namespaces=ns)) for root in roots]
    external = []
    for name in archive.namelist():
        if name.endswith(".rels"):
            tree = etree.fromstring(archive.read(name))
            external.extend(
                node.get("Target")
                for node in tree
                if node.get("TargetMode") == "External"
            )
    local_links = [
        link
        for link in external
        if re.search(r"file:|^[A-Za-z]:|localhost", link, re.I)
    ]

pdf = PdfReader(PDF).pages
words = len(
    re.findall(
        r"\b[\w-]+\b",
        (ROOT / "report/сценарий_текущего_доклада.md").read_text(encoding="utf-8"),
    )
)
source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert len(slide_files) == 26
assert len(pdf) == 26
assert notes == []
assert faces == ["Montserrat"]
assert motions == 0
assert local_links == []
assert source_sha == "6493a8565ccbd80beda5e32221b2e8f905544f06febb263125182300be5a1302"

report = {
    "slides": len(slide_files),
    "pdf_pages": len(pdf),
    "notes": len(notes),
    "fonts": faces,
    "motion_elements": motions,
    "local_external_links": local_links,
    "source_sha256": source_sha,
    "speech_words_including_headings": words,
    "pptx_sha256": hashlib.sha256(PPTX.read_bytes()).hexdigest(),
    "pdf_sha256": hashlib.sha256(PDF.read_bytes()).hexdigest(),
}
(QA / "validation/final_checks.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
