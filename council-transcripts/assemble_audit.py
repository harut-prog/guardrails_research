from pathlib import Path
import json,re
p=Path('council-transcripts'); mapping=json.loads((p/'mapping.json').read_text())
names=['contrarian','principles','expansionist','outsider','executor']
rus=dict(contrarian='Критик',principles='Первые принципы',expansionist='Расширение',outsider='Внешний читатель',executor='Исполнитель')
ranks={n:[] for n in names}; repaired={n:[] for n in names}; invalid=[];valid=[]
for n in names:
 text=(p/f'review-{n}.md').read_text(encoding='utf8')
 labels=re.findall(r'\d\. Response ([A-E])',text.split('FINAL RANKING:')[-1])
 own=next(k for k,v in mapping.items() if v==n)
 if len(labels)==5:labels=[x for x in labels if x!=own]
 good=len(labels)==4 and len(set(labels))==4 and own not in labels
 if good:
  valid.append(n)
  for i,k in enumerate(labels):ranks[mapping[k]].append(i+1)
 else:invalid.append(n)
 fixed=[x for x in labels if x!=own]
 fixed += [x for x in mapping if x!=own and x not in fixed]
 for i,k in enumerate(fixed):repaired[mapping[k]].append(i+1)
order=sorted(names,key=lambda n:sum(ranks[n])/len(ranks[n]))
table='**Рейтинг совета**\n\n| Подход | Средняя позиция | Учтено оценок |\n|---|---:|---:|\n'
table+='\n'.join(f'| {rus[n]} | {sum(ranks[n])/len(ranks[n]):.2f} | {len(ranks[n])} |' for n in order)
table+='\n\nУчтены три корректных ранжирования. Критик и рецензент первых принципов включили собственные ответы и пропустили чужие; их рейтинги исключены, содержательные замечания сохранены. Число оценок асимметрично. Средняя позиция является вспомогательным сигналом. '
reporder=sorted(names,key=lambda n:sum(repaired[n])/len(repaired[n]))
table+='Проверка чувствительности: при условном удалении самооценок и добавлении пропущенных ответов последними порядок: '+', '.join(rus[n] for n in reporder)+'. Это техническая проверка, неизвестные предпочтения рецензентов она не восстанавливает.'
answer=(p/'final-answer.md').read_text(encoding='utf8').replace('COUNCIL_RANKING_PLACEHOLDER',table)
(p/'final-answer.md').write_text(answer,encoding='utf8')
transcript='# Аудит НИР, 4 декабря 2026\n\n## Постановка вопроса\n\nКакие доказательные замечания к новой НИР как логическому продолжению предыдущей требуют исправления перед сдачей, особенно фактология и оформление? Проверять по местным требованиям, первичным данным, коду и истории Git; отделять подтвержденные ошибки от неподтвержденных утверждений и рекомендаций.\n\n## Источники контекста\n\nНовая: C:/Users/arutg/Downloads/НИР_Детекция_промпт-инъекций.docx. Предыдущая: C:/Users/arutg/Desktop/УИР.docx. Инструкция report/requirements/NIR_instruktsia_osen_2026.pdf, титульный шаблон, AGENTS.md, docs/pipeline/state.md, results/pipeline/synthetic-scale-20261130.md и ZIP, код генератора и обучения, data/synthetic_scale, docs/research. Исторические файлы: evidence/historical-md-index.txt и evidence/git-* с точными SOURCE. Получен индекс всех исторических markdown-путей; подробно прочитаны релевантные требования, протоколы, разделы и отчеты. Полное чтение каждого снимка каждого файла за всю историю не выполнялось. Веб-проверки председателя: evidence/web-checks.md и ссылки итогового ответа; визуальный контроль evidence/chair-visual.md и new-render.pdf.\n\n## Независимые советники\n'
for n in names:transcript+='\n### '+rus[n]+'\n\n'+(p/f'{n}-advisor.md').read_text(encoding='utf8')
transcript+='\n## Слепые рецензии\n'
for n in names:transcript+='\n### '+rus[n]+'\n\n'+(p/f'review-{n}.md').read_text(encoding='utf8')
transcript+='\n## Случайное соответствие букв\n\n'+json.dumps(mapping,ensure_ascii=False,indent=2)+'\n\n'+table+'\n\n## Итог председателя\n\n'+answer
(p/'nir-critical-audit-2026-12-04.md').write_text(transcript,encoding='utf8')
print(table)
