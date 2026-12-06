"""Agente híbrido con plan explícito, estado acotado y herramientas inyectables."""
from dataclasses import asdict
from chatbot import Chatbot, KB, normalizar, validar_campo


class InputError(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


def validate_text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1000:
        raise InputError('Escribe de 1 a 1000 caracteres.')
    return value.strip()


def validate_context(context):
    if not isinstance(context, dict):
        raise InputError('El contexto debe ser un objeto.')
    allowed = {'region', 'lado'}
    if set(context) - allowed:
        raise InputError('El contexto solo admite región y lateralidad.')
    out = {}
    for field, value in context.items():
        if not isinstance(value, str):
            raise InputError('Los datos descriptivos deben ser texto.')
        if value.strip():
            clean = validar_campo(field, value)
            if clean is None:
                raise InputError('Región o lateralidad no válida.')
            out[field] = clean
    return out


class Agent:
    def __init__(self, nlp, vision):
        self.nlp, self.vision = nlp, vision

    def run(self, text, image=None, context=None, state=None):
        text = validate_text(text)
        context = validate_context({} if context is None else context)
        bot = Chatbot(**state) if state else Chatbot()
        trace = ['validar_entrada']
        command = normalizar(text).strip()
        controls = {'ayuda', 'menu', 'registrar', 'cancelar', 'reiniciar',
                    'salir', 'adios', 'hasta luego', 'terminar', 'finalizar', 'clasificar'}
        # Reactivo: controles y captura prevalecen sobre el clasificador estadístico.
        if command in controls or bot.paso is not None or bot.cerrado:
            if command == 'clasificar' and bot.paso is None and not bot.cerrado:
                intent, score = 'clasificar', None
            else:
                trace.append('dialogo_estado')
                result = bot.responder(text)
                return {**result, 'trace': trace, 'visual': None,
                        'state': asdict(bot), 'nlp': {'source': 'control_o_dialogo'}}
        else:
            trace.append('clasificador_nlp')
            intent, score = self.nlp.predict(text)
        trace.append('planificar_' + intent)
        visual = None
        if intent == 'clasificar':
            if image is None:
                reply = 'Adjunta una imagen PNG o JPEG del ejercicio y vuelve a clasificar.'
                trace.append('solicitar_imagen')
            else:
                trace.append('inferir_vision')
                visual = self.vision.predict(image)
                if visual['abstencion']:
                    reply = ('Puntaje inferior a 0.60: me abstengo de asignar una categoría. '
                             'Revisa la imagen con el docente o profesional responsable.')
                    trace.append('abstenerse')
                else:
                    reply = (f"Estimación visual experimental: {visual['categoria']}. "
                             f"Puntaje softmax: {visual['puntaje']:.3f}; no es una probabilidad clínica. "
                             'Requiere revisión profesional.')
                    trace.append('comunicar_estimacion')
                if context:
                    reply += ' Datos confirmados por el usuario: ' + '; '.join(
                        f'{k}: {v}' for k, v in context.items()) + '.'
                reply += ' Dimensiones, profundidad y etiología no evaluadas.'
        elif intent == 'registrar':
            result = bot.responder('registrar')
            reply = result['respuesta']
            trace.append('iniciar_captura')
        elif intent in KB:
            reply = KB[intent]['respuesta']
            # La despedida detectada por ML también limpia la sesión.
            if intent == 'despedida':
                bot.responder('salir')
            trace.append('consultar_base_conocimiento')
        else:
            intent = 'desconocida'
            reply = ('No reconozco la solicitud con suficiente separación. '
                     'Escribe ayuda, registrar o clasificar.')
            trace.append('solicitar_aclaracion')
        return {'intencion': intent, 'respuesta': reply, 'visual': visual,
                'contexto_usuario': context, 'trace': trace, 'state': asdict(bot),
                'nlp': {'source': 'comando' if command in controls else 'svm', 'scores': score}}
