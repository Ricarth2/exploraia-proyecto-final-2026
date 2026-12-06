"""Prueba HTTP real. No sustituye modelos. Produce evidencia solo al ejecutarse."""
import argparse
import base64
import json
import os
from pathlib import Path
import statistics
import time
import requests

p=argparse.ArgumentParser()
p.add_argument('--url',required=True)
p.add_argument('--image',required=True,help='PNG/JPEG del ejercicio con derechos de uso verificados')
p.add_argument('--output',default='resultados_final/smoke_http.json')
args=p.parse_args()
url=args.url.rstrip('/')
headers={'X-API-Key':os.environ['EXPLORAIA_API_KEY']}
rows=[]

def check(name,path,expected=200,payload=None,auth=True):
    start=time.perf_counter()
    r=requests.get(url+path,headers=headers if auth else {},timeout=(5,120)) if payload is None else requests.post(
        url+path,json=payload,headers=headers if auth else {},timeout=(5,120))
    try: data=r.json()
    except ValueError: data={'error':'respuesta_no_json'}
    rows.append({'case':name,'status':r.status_code,'expected':expected,'passed':r.status_code==expected,
                 'latency_ms':(time.perf_counter()-start)*1000,
                 'request_id':data.get('request_id'),'intencion':data.get('intencion'),
                 'trace':data.get('trace'),'visual':data.get('visual')})
    return data

check('health','/health',auth=False)
check('ready_loads_real_models','/v1/ready')
check('nlp_real','/v1/agent',payload={'text':'qué iluminación necesito','consent':True})
image=base64.b64encode(Path(args.image).read_bytes()).decode()
check('vision_real','/v1/agent',payload={'text':'clasificar','consent':True,'image_base64':image})
r=check('start_registration','/v1/agent',payload={'text':'registrar','consent':True})
check('registration_state','/v1/agent',payload={'text':'hematoma','consent':True,'state_token':r.get('state_token')})
check('image_missing','/v1/agent',payload={'text':'clasificar','consent':True})
check('bad_image','/v1/agent',expected=400,payload={'text':'clasificar','consent':True,'image_base64':'dGVzdA=='})
check('no_consent','/v1/agent',expected=400,payload={'text':'ayuda','consent':False})
check('unauthorized','/v1/agent',expected=401,payload={'text':'ayuda','consent':True},auth=False)
check('tampered_state','/v1/agent',expected=400,payload={'text':'ayuda','consent':True,'state_token':'alterado'})
for i in range(20):
    check('warm_chat_'+str(i),'/v1/agent',payload={'text':'ayuda','consent':True})
warm=[r['latency_ms'] for r in rows if r['case'].startswith('warm_chat_')]
result={'url':url,'real_inference':True,'cases':rows,'all_passed':all(r['passed'] for r in rows),
        'warm_control_p50_ms':statistics.median(warm),
        'warm_control_p95_ms':sorted(warm)[18],
        'note':'Las 20 repeticiones miden comando ayuda; no estiman latencia CNN ni capacidad concurrente.'}
dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False,indent=2))
raise SystemExit(0 if result['all_passed'] else 1)
