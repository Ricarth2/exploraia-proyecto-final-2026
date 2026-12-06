import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s): cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)})
md('''# ExploraIA - API, pruebas y Cloudflare Tunnel
Versión de preparación; ejecutar y verificar antes de entregar. Usa un entorno Python compatible con TensorFlow 2.21 (recomendado 3.12). No subas fotografías identificables de pacientes. Este cuaderno no publica por sí solo la interfaz en Community Cloud.
''')
code('''from google.colab import files
from pathlib import Path
import zipfile, os, sys
uploaded=files.upload() # Selecciona ExploraIA_Proyecto_Final_Revision.zip
assert len(uploaded)==1, 'Carga solo el paquete del proyecto'
filename=next(iter(uploaded))
base=Path('/content/ExploraIA_final_run');base.mkdir(exist_ok=True)
with zipfile.ZipFile(filename) as z:
    for name in z.namelist():
        dest=(base/name).resolve()
        if base.resolve() not in dest.parents:
            raise ValueError('Ruta de archivo no válida')
    z.extractall(base)
project=base/'ExploraIA_Final'
assert (project/'api.py').is_file()
os.chdir(project)
print('Python:',sys.version)
''')
code('''%pip -q install -r requirements-api.txt pytest
import nltk
nltk.download('stopwords',raise_on_error=True)
''')
code('''import subprocess
subprocess.run([sys.executable,'tools/verify.py'],check=True)
subprocess.run([sys.executable,'-m','pytest','tests/api_cases.py','-q'],check=True)
''')
code('''import secrets, requests, time
os.environ['EXPLORAIA_API_KEY']=secrets.token_urlsafe(32)
os.environ['EXPLORAIA_STATE_SECRET']=secrets.token_urlsafe(32)
# Las claves no se escriben al repositorio. Evita capturas de valores.
api_log=open('/content/exploraia_api.log','w')
backend=subprocess.Popen([sys.executable,'api.py'],stdout=api_log,stderr=api_log)
headers={'X-API-Key':os.environ['EXPLORAIA_API_KEY']}
for i in range(30):
    try:
        r=requests.get('http://127.0.0.1:5000/health',timeout=2)
        if r.ok: break
    except requests.RequestException: pass
    time.sleep(1)
else: raise RuntimeError('La API no inició; revisa el log sin publicar secretos')
r=requests.get('http://127.0.0.1:5000/v1/ready',headers=headers,timeout=180)
r.raise_for_status()
print(r.json())
''')
md('''## Prueba real con imagen
Selecciona una fotografía del ejercicio con procedencia y permiso de uso revisados. Esta imagen se usa para inferencia; las pruebas anteriores emplean dobles para verificar el contrato de coordinación.
''')
code('''photos=files.upload()
assert len(photos)==1
photo=next(iter(photos))
subprocess.run([sys.executable,'tools/smoke.py','--url','http://127.0.0.1:5000',
                '--image',photo],check=True)
''')
md('''## Túnel de desarrollo
El binario se obtiene del repositorio oficial de Cloudflare. El túnel y Colab deben permanecer activos. La URL cambia al reiniciar y no constituye alojamiento permanente. No muestres la clave en el video.
''')
code('''import urllib.request, stat, re
binary=Path('/content/cloudflared')
urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',binary)
binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
tunnel=subprocess.Popen([str(binary),'tunnel','--url','http://127.0.0.1:5000'],
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
api_public=None
for line in tunnel.stdout:
    match=re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com',line)
    if match:
        api_public=match.group(0);break
assert api_public, 'El túnel no proporcionó una URL'
print('API_BASE_URL:',api_public)
''')
md('''Configura en los secretos de Community Cloud la URL anterior y `EXPLORAIA_API_KEY` con el valor de la variable de entorno. Consúltala solo de forma privada, no la incluyas en capturas, video o repositorio. Publica `app.py` desde tu repositorio GitHub. Cuando la web sea accesible, prueba las funciones desde su URL pública y guarda capturas reales.
''')
code('''subprocess.run([sys.executable,'tools/smoke.py','--url',api_public,'--image',photo,
                '--output','resultados_final/smoke_public_http.json'],check=True)
# Descarga la evidencia recién ejecutada; no contiene claves ni el token de sesión.
files.download('resultados_final/smoke_public_http.json')
''')
(root/'ExploraIA_Despliegue.ipynb').write_text(json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5},ensure_ascii=False,indent=2),'utf-8')
