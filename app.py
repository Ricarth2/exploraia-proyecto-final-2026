"""Interfaz Streamlit. La inferencia siempre cruza la API REST Flask."""
import base64
import json
from pathlib import Path
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ExploraIA', page_icon='🔎', layout='wide')
st.title('ExploraIA')
st.caption('Laboratorio educativo de descripción de hallazgos cutáneos')
st.info('Usa imágenes del ejercicio sin datos identificables. Las categorías son experimentales y requieren revisión profesional.')


def setting(name, default=''):
    import os
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return os.getenv(name, default)


api_url = setting('API_BASE_URL').rstrip('/')
api_key = setting('EXPLORAIA_API_KEY')
headers = {'X-API-Key': api_key}
if 'history' not in st.session_state:
    st.session_state.history = []
    st.session_state.state_token = None

with st.sidebar:
    st.header('Tu sesión')
    consent = st.checkbox('Confirmo que usaré datos de demostración sin personas identificables.')
    if st.button('Borrar conversación y registro', use_container_width=True):
        st.session_state.history = []
        st.session_state.state_token = None
        st.rerun()
    st.caption('La conversación se conserva en esta sesión. El estado firmado expira a los 30 minutos. No compartas el dispositivo durante el ejercicio.')
    if st.button('Comprobar servicio', use_container_width=True):
        if not api_url:
            st.warning('El servicio todavía no está configurado.')
        else:
            try:
                response = requests.get(api_url+'/health', timeout=(5, 10))
                response.raise_for_status()
                st.success('API accesible')
                st.json(response.json())
            except (requests.RequestException, ValueError):
                st.error('No fue posible contactar al servicio. Intenta más tarde.')

chat, evidence, about = st.tabs(['Conversación e imagen', 'Resultados del avance 2', 'Cómo usarlo'])
with chat:
    left, right = st.columns([1, 2])
    with left:
        st.subheader('Imagen del ejercicio')
        uploaded = st.file_uploader('PNG o JPEG, máximo 5 MB', type=['png','jpg','jpeg'])
        raw = uploaded.getvalue() if uploaded else None
        image_ok = raw is None or len(raw) <= 5*1024*1024
        if raw and not image_ok:
            st.error('La imagen supera 5 MB. Reduce el archivo.')
        elif raw:
            st.image(raw, caption='Imagen aportada por el usuario', use_container_width=True)
        region = st.text_input('Región confirmada por ti (opcional)', max_chars=100)
        side = st.selectbox('Lateralidad confirmada por ti', ['no determinada','derecho','izquierdo','central'])
        st.caption('La región y el lado son datos del usuario. La imagen no permite medir sin una escala validada.')
    with right:
        st.subheader('Asistente')
        st.caption('Prueba: ayuda · fotografía · privacidad · registrar · clasificar')
        for turn in st.session_state.history:
            with st.chat_message(turn['role']):
                st.write(turn['text'])
        with st.form('question', clear_on_submit=True):
            text = st.text_input('Escribe tu mensaje', max_chars=1000)
            submit = st.form_submit_button('Enviar', disabled=not consent or not image_ok)
        if submit:
            if not text.strip():
                st.warning('Escribe un mensaje antes de enviar.')
            elif not api_url or not api_key:
                st.error('El servicio de inferencia aún no está configurado. Consulta al responsable del despliegue.')
            else:
                payload = {'text':text, 'consent':True,
                           'context':{'region':region,'lado':side},
                           'state_token':st.session_state.state_token}
                if raw:
                    payload['image_base64'] = base64.b64encode(raw).decode('ascii')
                try:
                    with st.spinner('Coordinando los componentes…'):
                        response = requests.post(api_url+'/v1/agent', json=payload, headers=headers, timeout=(5, 90))
                    result = response.json()
                    if not response.ok:
                        st.error(result.get('message','No se completó la operación.'))
                        st.caption('Referencia: '+result.get('request_id','no disponible'))
                    else:
                        st.session_state.state_token = result['state_token']
                        st.session_state.history.extend([{'role':'user','text':text},
                                                         {'role':'assistant','text':result['respuesta']}])
                        st.session_state.history = st.session_state.history[-30:]
                        st.session_state.last_result = result
                        st.rerun()
                except requests.Timeout:
                    st.error('La inferencia tardó demasiado. Verifica el servicio antes de volver a enviar.')
                except (requests.RequestException, ValueError):
                    st.error('No se pudo comunicar con la API. Comprueba la conexión e intenta más tarde.')
        if st.session_state.get('last_result') and st.session_state.history:
            with st.expander('Flujo del agente y resultado estructurado'):
                result = {k:v for k,v in st.session_state.last_result.items() if k != 'state_token'}
                st.json(result)

with evidence:
    st.caption('Evaluación recuperada del avance 2. No constituye validación clínica ni una nueva prueba del despliegue.')
    for name, title in [('metricas_texto.json','Intenciones'),('metricas_vision.json','Visión')]:
        m = json.loads((ROOT/'resultados'/name).read_text('utf-8'))
        st.subheader(title)
        c1,c2,c3 = st.columns(3)
        c1.metric('Exactitud',f"{m['accuracy']:.1%}")
        c2.metric('F1 macro',f"{m['f1_macro']:.3f}")
        c3.metric('Ejemplos de prueba',m['n_prueba'])
        st.dataframe([{'clase':k,**v} for k,v in m['reporte'].items() if k in m['etiquetas']], hide_index=True)

with about:
    st.markdown('''1. Confirma el uso de datos de demostración.
2. Pregunta por fotografía, anatomía, medición, privacidad o límites.
3. Adjunta una imagen y escribe **clasificar** para ejecutar el modelo visual.
4. Escribe **registrar** para capturar tus observaciones, o **cancelar** para borrar el registro.
5. Consulta la traza para ver qué componentes coordinó el agente.

El sistema no determina diagnóstico, tratamiento, hidratación, edad, sexo, profundidad ni urgencia.
La categoría “sin lesión etiquetada” describe una clase del conjunto de datos; no acredita salud.
Los puntajes del clasificador no son probabilidades clínicas. No envíes expedientes ni fotografías de pacientes.''')
