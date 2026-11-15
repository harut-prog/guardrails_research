from pathlib import Path
from PIL import Image, ImageDraw
p = Path(r'C:\Users\arutg\Desktop\МИФИ\НИР Осень\report\qa\презентация\rendered')
files = sorted(p.glob('*.PNG'), key=lambda p: int(''.join(c for c in p.stem if c.isdigit())))
for start in (0, 9):
    canvas = Image.new('RGB', (1440, 900), '#CCCCCC')
    draw = ImageDraw.Draw(canvas)
    for i, f in enumerate(files[start:start + 9]):
        im = Image.open(f)
        im.thumbnail((472, 266))
        x, y = (i % 3) * 480 + 4, (i // 3) * 300 + 24
        canvas.paste(im, (x, y))
        draw.text((x, y - 19), str(start + i + 1), fill='black')
    canvas.save(p.parent / f'contact_{start + 1}.png')