from pathlib import Path
import pdfplumber
root = Path(r"C:\Users\arutg\Desktop\MEPhI\Diploma")
src = root / "report" / "requirements" / "NIR_instruktsia_osen_2026.pdf"
lines = []
with pdfplumber.open(src) as pdf:
    print("pages", len(pdf.pages))
    for i, page in enumerate(pdf.pages, 1):
        lines.append(f"\n===== PAGE {i} =====")
        lines.append(page.extract_text() or "")
(root / ".tmp" / "gost" / "instruktsia.txt").write_text("\n".join(lines), encoding="utf-8")
