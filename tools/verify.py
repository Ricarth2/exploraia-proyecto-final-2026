"""Evidencia local reproducible sin dependencias de inferencia."""
import csv
import hashlib
import json
import platform
import sys
import time
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'resultados_final'
OUT.mkdir(exist_ok=True)

class Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.rows.append({'test':test.id(), 'status':'passed'})
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.rows.append({'test':test.id(), 'status':'failed'})
    def addError(self, test, err):
        super().addError(test, err)
        self.rows.append({'test':test.id(), 'status':'error'})

suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_core.py')
start = time.perf_counter()
result = unittest.TextTestRunner(verbosity=2, resultclass=Recorder).run(suite)
record = {'utc':datetime.now(timezone.utc).isoformat(), 'python':platform.python_version(),
          'scope':'Coordinación con dobles explícitos y 18 conversaciones originales; sin CNN, SVM, Flask ni navegador.',
          'seconds':time.perf_counter()-start,'tests':result.testsRun,
          'successful':result.wasSuccessful(),'rows':result.rows}
(OUT/'pruebas_core.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf-8')

checks=[]
for kind, label in [('texto','intenciones'),('vision','imágenes')]:
    m=json.loads((ROOT/f'resultados/metricas_{kind}.json').read_text('utf-8'))
    matrix=m['matriz']
    n=sum(map(sum,matrix))
    acc=sum(matrix[i][i] for i in range(len(matrix)))/n
    rows=list(csv.DictReader((ROOT/f'resultados/predicciones_{kind}.csv').open(encoding='utf-8')))
    acc_csv=sum(x['real']==x['predicha'] for x in rows)/len(rows)
    ok=abs(acc-m['accuracy'])<1e-12 and abs(acc_csv-acc)<1e-12 and len(rows)==n
    checks.append({'artifact':kind,'n':n,'accuracy_from_matrix':acc,'accuracy_from_csv':acc_csv,'consistent':ok})

df=list(csv.DictReader((ROOT/'datos/manifiesto_imagenes.csv').open(encoding='utf-8')))
groups={s:{x['grupo'] for x in df if x['particion']==s} for s in ['entrenamiento','validacion','prueba']}
disjoint=all(groups[a].isdisjoint(groups[b]) for a,b in [('entrenamiento','validacion'),('entrenamiento','prueba'),('validacion','prueba')])
original=json.loads((ROOT/'resultados/pruebas_reglas.json').read_text('utf-8'))
out={'checks':checks, 'perceptual_groups_disjoint':disjoint,
     'original_chatbot_conversations_correct':original['aciertos'],
     'original_chatbot_conversations_total':original['total'],
     'note':'Verifica consistencia de evidencia recuperada, no repite inferencia visual ni valida pacientes externos.'}
(OUT/'auditoria_evidencias.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
sys.exit(0 if result.wasSuccessful() and all(x['consistent'] for x in checks) and disjoint else 1)
