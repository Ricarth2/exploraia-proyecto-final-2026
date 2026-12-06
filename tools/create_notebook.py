import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s): cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)})
md('''# ExploraIA - API, pruebas y Cloudflare Tunnel
Procedimiento reproducible de despliegue. La ejecución documentada utilizó Python 3.13.18 y TensorFlow 2.21. No subas fotografías identificables de pacientes. Este cuaderno no publica por sí solo la interfaz en Community Cloud. Colab y los túneles son temporales.
''')
code('''from google.colab import files
from pathlib import Path
import os, sys, subprocess
project=Path('/content/ExploraIA_Final')
if not project.exists():
    subprocess.run(['git','clone','--depth','1','https://github.com/Ricarth2/exploraia-proyecto-final-2026.git',str(project)],check=True)
assert (project/'api.py').is_file()
os.chdir(project)
print('Python:',sys.version)
print('Commit:',subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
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
processes=[]
def open_tunnel(port):
    log=Path('/content/tunnel_'+str(port)+'.log')
    handle=log.open('w')
    process=subprocess.Popen([str(binary),'tunnel','--url','http://127.0.0.1:'+str(port),'--protocol','http2'],stdout=handle,stderr=subprocess.STDOUT)
    processes.append(process)
    for _ in range(60):
        text=log.read_text()
        match=re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com',text)
        if match:return match.group(0)
        if process.poll() is not None:
            raise RuntimeError(text[-2000:])
        time.sleep(1)
    process.terminate()
    raise RuntimeError('Sin URL en 60 s. Revisa el log; ante 429 espera antes de reintentar.')
api_public=open_tunnel(5000)
print('API_BASE_URL:',api_public)
''')
md('''Configura en los secretos de Community Cloud la URL anterior y `EXPLORAIA_API_KEY` con el valor de la variable de entorno. Consúltala solo de forma privada, no la incluyas en capturas, video o repositorio. Publica `app.py` desde tu repositorio GitHub. Cuando la web sea accesible, prueba las funciones desde su URL pública y guarda capturas reales.
''')
code('''subprocess.run([sys.executable,'tools/smoke.py','--url',api_public,'--image',photo,
                '--output','resultados_final/smoke_public_http.json'],check=True)
# Descarga la evidencia recién ejecutada; no contiene claves ni el token de sesión.
files.download('resultados_final/smoke_public_http.json')
''')
md('''## Interfaz temporal opcional
Para una demostración previa a Community Cloud puedes ejecutar también Streamlit en Colab. La misma clave se transmite por variables de entorno, sin imprimirse. La URL de la interfaz deja de funcionar cuando termina la sesión.
''')
code('''subprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt'],check=True)
os.environ['API_BASE_URL']=api_public
ui_log=open('/content/exploraia_ui.log','w')
frontend=subprocess.Popen([sys.executable,'-m','streamlit','run','app.py','--server.port','8501','--server.headless','true','--browser.gatherUsageStats','false'],stdout=ui_log,stderr=ui_log)
for _ in range(40):
    try:
        if requests.get('http://127.0.0.1:8501/_stcore/health',timeout=2).ok:break
    except requests.RequestException:pass
    time.sleep(1)
else:raise RuntimeError('Streamlit no inició; revisa el log')
ui_public=open_tunnel(8501)
print('INTERFAZ_PUBLICA:',ui_public)
''')
(root/'ExploraIA_Despliegue.ipynb').write_text(json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5},ensure_ascii=False,indent=2),'utf-8')
