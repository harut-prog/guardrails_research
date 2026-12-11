from docx import Document
p=Document(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\word-gost\report\НИР_промпт_инъекции_черновик.docx")
from collections import Counter
texts=[x.text.strip() for x in p.paragraphs if x.text.strip()]
for t in texts:
    if t.startswith("1 Актуальность") or t.startswith("2 Подготовка") or t.startswith("ВВЕДЕНИЕ"):
        print(repr(t))
print("paragraphs", len(texts))
# show first 40 texts with indexes
for i,t in enumerate(texts[:50]):
    print(i, repr(t[:80]))
