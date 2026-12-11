from pptx import Presentation
p=Presentation(r"report\НИР_презентация_переработанная.pptx")
p.slides[8].notes_slide.notes_text_frame.text = "Схема показывает стандартный блок двунаправленного энкодера. Horizon использует 22 таких блока с размерностью 384. Слева вход, справа два логита. Схема составлена для доклада."
p.slides[13].notes_slide.notes_text_frame.text = "Wolf Defender Small использует компактный энкодер mmBERT-small и отдельную голову на два класса. Доверенную задачу модель не получает. Схема составлена для доклада."
p.save(r"report\НИР_презентация_переработанная.pptx")
print("notes updated")
