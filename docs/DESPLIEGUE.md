# Despliegue verificable

## API y túnel

1. Ejecuta `ExploraIA_Despliegue.ipynb` en Colab con el paquete fuente. Instala dependencias, prepara stopwords y ejecuta las pruebas. No se necesita reentrenar la CNN: el archivo `.keras` está incluido.
2. Arranca `api.py` con una clave aleatoria. Comprueba `/health` y `/v1/ready`. La segunda ruta confirma carga de modelos, sin sustituirlos por resultados guardados.
3. Descarga `cloudflared` desde Cloudflare o su repositorio oficial. Ejecuta `cloudflared tunnel --url http://127.0.0.1:5000`. Conserva la URL HTTPS realmente emitida.
4. Configura esa URL y la clave API en los secretos de Streamlit. El navegador del visitante nunca necesita conocer la clave: la usa el servidor de Streamlit.
5. Mantén vivo el backend y el túnel. Un Quick Tunnel termina al cerrar el proceso, cambia de hostname al reiniciar y no garantiza disponibilidad. Colab puede finalizar la sesión. Para una entrega con revisión posterior es preferible un servidor persistente y túnel con nombre.

## GitHub y Community Cloud

1. Publica la carpeta fuente en un repositorio del estudiante. Excluye secretos, fotos, entornos virtuales y logs. El modelo de 19 MB no requiere Git LFS por su tamaño individual.
2. En Community Cloud selecciona el repositorio, rama y `app.py`. Selecciona Python 3.12.
3. En Advanced settings añade `API_BASE_URL` y `EXPLORAIA_API_KEY`. Nunca los agregues al código. `requirements.txt` solo instala la interfaz; la API tiene `requirements-api.txt` separado.
4. Espera a que la app responda desde su URL pública y prueba la API con un visitante sin sesión de administrador.
5. Ejecuta `tools/smoke.py` sobre la URL del túnel. Recorre la web: ayuda, clasificación con imagen, registro, cancelación y error de archivo. No presentes una captura del código como prueba de funcionamiento web.
6. Actualiza `deployment_status.json` con las URL verificadas, fecha de comprobación y resultado. Añade las capturas reales a `docs/evidencias_despliegue/` sin claves ni pestañas privadas.

## Capturas y video

Captura la web funcionando con su URL, el repositorio con su commit, el panel de Community Cloud sin secretos y una respuesta de clasificación con traza. La salida de un comando de túnel puede ser evidencia adicional; oculta información personal ajena al proyecto.

Graba entre 5 y 10 minutos siguiendo `GUION_VIDEO.md`. Verifica duración, audio y apertura del archivo resultante. Añade un enlace accesible al evaluador o el archivo según los límites del curso.

## Entrega en Canvas

Carga el PDF y el ZIP que incluya enlaces y evidencias terminadas. Comprueba que aparecen en el área de archivos y que no exceden los límites. La casilla de licencia y autoría debe revisarse con el estudiante antes de aceptarla. Después de presentar la tarea, verifica el recibo y la hora de entrega.

Estado al 6 de diciembre: GitHub y el despliegue temporal Colab/Cloudflare fueron comprobados. Video WebM de 389.704 s validado. Community Cloud y presentación en Canvas pendientes; ver deployment_status.json. Una sesión inactiva de Colab se desconectó y se restauró con nuevas URLs.


Actualización: Canvas muestra Tarea bloqueada desde el cierre del 5 de diciembre de 2026 a las 23:59. No permite cargar archivos ni presentar. Se necesita habilitación de entrega tardía por el docente. GitHub Actions: dos ejecuciones completadas correctamente.
