from pptx import Presentation
p=Presentation(r"C:\Users\arutg\.local\share\opencode\worktree\a3f874\deck-actuality\report\НИР_презентация_переработанная.pptx")
for idx in [4,5]:
    print("=== slide",idx+1)
    for sh in p.slides[idx].shapes:
        print(sh.shape_type, repr(sh.name), sh.left, sh.top, sh.width, sh.height)
