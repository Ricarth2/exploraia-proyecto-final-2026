"""API Flask: inferencia coordinada, estados firmados y telemetría sin contenido."""
import base64
import binascii
from collections import deque
import hmac
import json
import logging
import os
import secrets
import threading
import time
import uuid
from flask import Flask, jsonify, request, g
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from werkzeug.exceptions import HTTPException
from agent import Agent, InputError, ModelUnavailable
from services import TextService, VisionService

LOG = logging.getLogger('exploraia')


def create_app(agent=None, api_key=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 7 * 1024 * 1024
    key = api_key if api_key is not None else os.getenv('EXPLORAIA_API_KEY', '')
    if not key or len(key) < 24:
        raise RuntimeError('Configura EXPLORAIA_API_KEY con al menos 24 caracteres.')
    signer = URLSafeTimedSerializer(os.getenv('EXPLORAIA_STATE_SECRET') or secrets.token_hex(32), salt='exploraia-v1')
    agent = agent or Agent(TextService(), VisionService())
    records = deque(maxlen=1000)
    lock = threading.Lock()
    slots = threading.BoundedSemaphore(2)

    @app.before_request
    def before():
        g.request_id, g.start = uuid.uuid4().hex, time.perf_counter()
        if request.path != '/health':
            supplied = request.headers.get('X-API-Key', '')
            if not hmac.compare_digest(supplied, key):
                return jsonify(error='unauthorized', message='Acceso al servicio no autorizado.',
                               request_id=g.request_id), 401

    @app.after_request
    def after(response):
        ms = round((time.perf_counter() - g.start)*1000, 3)
        response.headers['X-Request-ID'] = g.request_id
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        with lock:
            records.append({'status': response.status_code, 'ms': ms})
        LOG.info(json.dumps({'request_id': g.request_id, 'method': request.method,
                            'status': response.status_code, 'ms': ms}))
        return response

    @app.errorhandler(InputError)
    def input_error(exc):
        return jsonify(error='invalid_input', message=str(exc), request_id=g.request_id), 400

    @app.errorhandler(ModelUnavailable)
    def unavailable(exc):
        return jsonify(error='model_unavailable', message=str(exc), request_id=g.request_id), 503

    @app.errorhandler(Exception)
    def unexpected(exc):
        if isinstance(exc, HTTPException):
            return jsonify(error='http_error', message=exc.name, request_id=g.request_id), exc.code
        LOG.error(json.dumps({'request_id': g.request_id, 'error_type': type(exc).__name__}))
        return jsonify(error='internal_error', message='No se completó la operación. Usa el identificador para reportarla.',
                       request_id=g.request_id), 500

    @app.get('/health')
    def health():
        return jsonify(status='up', version='1.0.0',
                       nlp_loaded=getattr(agent.nlp, 'model', None) is not None,
                       vision_loaded=getattr(agent.vision, 'model', None) is not None)

    @app.get('/v1/ready')
    def ready():
        agent.nlp.load()
        agent.vision.load()
        return jsonify(status='ready', version='1.0.0')

    @app.get('/v1/metrics')
    def metrics():
        with lock:
            sample = list(records)
        durations = sorted(x['ms'] for x in sample)
        return jsonify(window=len(sample), window_limit=1000,
                       errors=sum(x['status'] >= 400 for x in sample),
                       p50_ms=durations[int((len(durations)-1)*.50)] if durations else None,
                       p95_ms=durations[int((len(durations)-1)*.95)] if durations else None,
                       note='Ventana en memoria; incluye salud y errores, no mide usuarios únicos.')

    @app.post('/v1/agent')
    def infer():
        if not request.is_json:
            raise InputError('Envía application/json.')
        data = request.get_json()
        if not isinstance(data, dict) or set(data) - {'text','image_base64','context','state_token','consent'}:
            raise InputError('Estructura o campos no válidos.')
        if data.get('consent') is not True:
            raise InputError('Confirma que usas datos de demostración no identificables.')
        raw = data.get('image_base64')
        image = None
        if raw is not None:
            if not isinstance(raw, str) or len(raw) > 7_000_000:
                raise InputError('Imagen no válida o demasiado grande.')
            try:
                image = base64.b64decode(raw, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise InputError('Codificación base64 no válida.') from exc
        state = None
        token = data.get('state_token')
        if token:
            if not isinstance(token, str) or len(token) > 10000:
                raise InputError('Estado de sesión no válido.')
            try:
                state = signer.loads(token, max_age=1800)
            except (BadSignature, SignatureExpired) as exc:
                raise InputError('La sesión expiró o no es válida. Reinicia la conversación.') from exc
        if not slots.acquire(blocking=False):
            response = jsonify(error='busy', message='Servicio ocupado; intenta de nuevo en unos segundos.',
                               request_id=g.request_id)
            response.headers['Retry-After'] = '3'
            return response, 429
        try:
            result = agent.run(data.get('text'), image, data.get('context', {}), state)
            result['state_token'] = signer.dumps(result.pop('state'))
            result['request_id'] = g.request_id
            return jsonify(result)
        finally:
            slots.release()

    return app


if __name__ == '__main__':
    from waitress import serve
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    serve(create_app(), host='127.0.0.1', port=5000, threads=4)
