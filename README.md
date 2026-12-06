# ExploraIA - Proyecto final MBIA2602

Prototipo educativo para coordinar un chatbot en español, un clasificador de intenciones TF-IDF/SVM, una CNN EfficientNetB0 y un agente híbrido. Interfaz Streamlit y API REST Flask. Autor del avance recuperado: Ricardo Arturo Mc Donald Hernández, matrícula 07311584, Tecmilenio.

## Estado verificable

Se recuperaron el código del avance 2, el modelo entrenado y sus evidencias originales. Se implementaron la nueva API, interfaz y agente. Se ejecutaron 17 pruebas del núcleo, que incluyen las 18 conversaciones guionizadas originales. Las matrices y archivos CSV de las evaluaciones previas son consistentes.

**Verificado el 6 de diciembre de 2026:** 12 casos Flask aprobados; 31 casos HTTP con modelos reales; recorrido web y video de 6:30. GitHub publicado. Streamlit y Flask se ejecutaron en Colab con Cloudflare. La URL temporal restaurada es https://vacation-adjustments-cord-hired.trycloudflare.com y requiere procesos activos.

**Pendiente:** publicación específica en Streamlit Community Cloud. Canvas cerró el 5 de diciembre a las 23:59 y muestra Tarea bloqueada; se requiere habilitación tardía para presentar. Dos ejecuciones de GitHub Actions aprobaron. Consulta `deployment_status.json`. Los resultados medidos están en `resultados_final/`. La interrupción por inactividad y el cambio de URL están documentados.

| Componente | Resultado recuperado | Muestra |
|---|---:|---:|
| Clasificador de intenciones | Exactitud 0.750; F1 macro 0.739 | 40 frases sintéticas de prueba |
| Clasificador visual | Exactitud 0.923; F1 macro 0.907 | 91 imágenes de prueba |
| Chatbot por reglas | 18/18 conversaciones guionizadas correctas | 18 conversaciones |

Son resultados académicos internos. No constituyen validación clínica ni pruebas de la nueva web desplegada.

## Ejecución local

Usa Python 3.12 en un entorno virtual. Desde esta carpeta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m nltk.downloader stopwords
```

En una terminal configura claves aleatorias, sin pegarlas en GitHub ni mostrarlas en el video:

```powershell
$env:EXPLORAIA_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:EXPLORAIA_STATE_SECRET = python -c "import secrets; print(secrets.token_urlsafe(32))"
python api.py
```

Crea `.streamlit/secrets.toml` a partir del ejemplo. Coloca `API_BASE_URL="http://127.0.0.1:5000"` y la misma clave API. En otra terminal del entorno virtual:

```powershell
streamlit run app.py
```

El servidor está limitado a loopback. Para publicación usa el túnel documentado. No habilites el servidor de desarrollo Flask con debug.

## Pruebas

```powershell
python tools/verify.py
pytest tests/api_cases.py -q
python tools/smoke.py --url http://127.0.0.1:5000 --image ruta/a/imagen_del_ejercicio.png
```

`verify.py` usa dobles explícitos para el agente y comprueba archivos de evidencia; no necesita TensorFlow. `api_cases.py` prueba el contrato Flask con dobles. `smoke.py` usa la API y modelos reales y exige una imagen autorizada. Su salida solo existe después de ejecutarlo. `/v1/ready` carga ambos modelos; `/health` únicamente demuestra que el proceso responde.

## Organización

| Ruta | Función |
|---|---|
| `app.py` | Interfaz y cliente HTTP |
| `api.py` | Autenticación API, estados firmados y errores |
| `agent.py` | Coordinación reactiva y plan por intención |
| `services.py` | Adaptadores reales SVM y CNN |
| `chatbot.py` | Base de conocimiento y captura con validación |
| `texto.py`, `vision.py` | Entrenamiento del avance 2 |
| `legacy/` | Código original preservado |
| `datos/` | Corpus y manifiesto; sin fotografías |
| `resultados/` | Modelo y resultados recuperados |
| `resultados_final/` | Pruebas realizadas en la integración nueva |
| `docs/` | Informe, arquitectura, despliegue y guion |
| `ExploraIA_Despliegue.ipynb` | Preparación reproducible de API en Colab |

## Uso y límites

Elige datos de demostración no identificables. Escribe ayuda, fotografía, privacidad, registrar o clasificar. Para clasificar adjunta PNG/JPEG de hasta 5 MB y 16 megapíxeles. El usuario confirma región y lateralidad. La CNN no predice esos campos ni mide centímetros. Las salidas por debajo de 0.60 se abstienen. El puntaje softmax no es una probabilidad clínica.

No hay diagnóstico, tratamiento, evaluación de urgencia, edad, sexo, hidratación ni profundidad. “Sin lesión etiquetada” es una clase del dataset. No implica ausencia de enfermedad. No se guardan imágenes en el servidor de aplicación. Los textos y el estado permanecen en la sesión del navegador; el token está firmado, no cifrado, y expira a los 30 minutos. Usa solo datos no sensibles. El proveedor del túnel y el alojamiento participan en el tránsito de datos.

El dataset del avance es `rupeshsah/wound`, revisión `540a4df51ee02acc927c9379de98f8c64e434aee`. La tarjeta declara Apache-2.0; esa declaración no demuestra por sí sola consentimiento de sujetos ni trazabilidad de todas las imágenes. No redistribuimos fotografías. Revisa procedencia y autorización antes de ampliar el uso.

## Créditos y asistencia

Modelo y evaluación recuperados del avance previo. Integración y documentación preparadas con asistencia de IA y pendientes de revisión del estudiante. Antes de aceptar una declaración de autoría en la plataforma, revisa las reglas de uso de IA de tu curso y describe la asistencia recibida cuando corresponda.
