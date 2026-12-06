"""Pruebas del contrato Flask con dobles; ejecutar pytest tests/api_cases.py."""
import base64
import pytest
from api import create_app
from agent import Agent
from tests.test_core import FakeNLP, FakeVision

KEY = 'test-only-key-32-characters-long!'

@pytest.fixture
def client():
    app = create_app(Agent(FakeNLP(), FakeVision()), api_key=KEY)
    app.config['TESTING'] = True
    return app.test_client()

def post(client, **data):
    return client.post('/v1/agent', json={'text':'ayuda','consent':True, **data}, headers={'X-API-Key':KEY})

def test_health(client):
    assert client.get('/health').status_code == 200

def test_no_key(client):
    assert client.post('/v1/agent', json={'text':'ayuda'}).status_code == 401

def test_agent_contract(client):
    r = post(client)
    assert r.status_code == 200
    assert {'intencion','respuesta','trace','state_token','request_id'} <= set(r.json)
    assert 'state' not in r.json

def test_consent(client):
    assert post(client, consent=False).status_code == 400

def test_corrupt_base64(client):
    assert post(client, image_base64='%%%').status_code == 400

def test_tampered_state(client):
    assert post(client, state_token='alterado').status_code == 400

def test_state_roundtrip(client):
    r = post(client, text='registrar')
    r = post(client, text='hematoma', state_token=r.json['state_token'])
    assert r.status_code == 200
    assert r.json['intencion'] == 'dato_registro'

def test_visual_coordinated(client):
    r = post(client, text='clasificar', image_base64=base64.b64encode(b'test-double').decode())
    assert r.status_code == 200
    assert 'inferir_vision' in r.json['trace']

def test_error_model(client):
    app = create_app(Agent(FakeNLP(), FakeVision(fail=True)), api_key=KEY)
    c = app.test_client()
    assert post(c, text='clasificar', image_base64=base64.b64encode(b'test-double').decode()).status_code == 503

def test_metrics(client):
    post(client)
    assert client.get('/v1/metrics', headers={'X-API-Key':KEY}).json['window'] >= 1

def test_oversize(client):
    assert post(client, image_base64='A'*7_400_000).status_code == 413

def test_unknown_fields(client):
    assert post(client, surprise='value').status_code == 400
