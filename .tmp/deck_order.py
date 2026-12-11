from pptx import Presentation
p=Presentation(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality\report\НИР_презентация_переработанная.pptx")
print("slides", len(p.slides))
for i,s in enumerate(p.slides,1):
    texts=[sh.text_frame.text.split("\n")[0] for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    print(i, " | ".join(texts[:2]))
