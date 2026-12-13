import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

folder=Path('experiments/colab')
package=folder/'round3_input.zip'
with ZipFile(package,'w',ZIP_DEFLATED) as z:
    for p in Path('data/round3').iterdir():
        if p.is_file(): z.write(p,p.name)
    for name in ['experiments/dataset.py','gateway/horizon.py','gateway/wolf.py','gateway/fusion.py']:
        z.write(name)
    z.write('experiments/round3.py','run.py')
    for key,path,src in [('old','synthetic-scale-20261130','training/'),('v2','generalization_round_result_20261213T165520412004Z','horizon_v2/training/')]:
        with ZipFile('results/pipeline/'+path+'.zip') as old:
            data=old.read(src+'trainable_state.pt')
            assert hashlib.sha256(data).hexdigest()==json.loads(old.read(src+'manifest.json'))['weights_sha256']
            z.writestr(key+'.pt',data)
sha=hashlib.sha256(package.read_bytes()).hexdigest()
code=f"""from google.colab import files
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import tempfile, hashlib, subprocess, sys, torch
assert torch.cuda.is_available(), 'Выберите GPU'
upload=files.upload()
data=next(iter(upload.values()))
if hashlib.sha256(data).hexdigest() != '{sha}':
    raise ValueError('Нужен round3_input.zip')
work=Path(tempfile.mkdtemp(dir='/content'))
with ZipFile(BytesIO(data)) as archive:
    archive.extractall(work)
subprocess.run([sys.executable,'-u','run.py'],cwd=work,check=True)
files.download(str(work/'round3_result.zip'))
"""
ast.parse(code)
with ZipFile(package) as z:
    assert z.testzip() is None
    for name in z.namelist():
        if name.endswith('.py'): compile(z.read(name),name,'exec')
nb=json.loads((folder/'generalization_round.ipynb').read_bytes())
nb['cells']=nb['cells'][:3]
nb['cells'][0]['source']=['# Три класса и проверка расхождений\nВыберите GPU, запустите все ячейки и загрузите round3_input.zip. Обучение идет три эпохи. Выбор по macro-F1 на валидации. Автоматически скачивается round3_result.zip. В матрицах строки соответствуют меткам 0/1/2, столбцы допуску, блокировке и разбору. Проверяйте judge.errors и judge.failure. Метки агента не проверены человеком.']
nb['cells'][2]['source']=code.splitlines(True)
(folder/'round3.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf8')
