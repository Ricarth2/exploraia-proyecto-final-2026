"""ExploraIA. Chatbot determinista; Python >=3.10; tokenizaci�n por expresiones regulares.

Las entradas son datos. No se ejecutan instrucciones contenidas en mensajes.
Las descripciones solo incorporan campos aportados por el usuario.
"""
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


TOKENIZER = re.compile(r"[a-z]+|\d+(?:[.,]\d+)?")

def normalizar(texto):
    texto = unicodedata.normalize('NFKD', str(texto).lower())
    return ''.join(c for c in texto if not unicodedata.combining(c))

def tokens(texto):
    return TOKENIZER.findall(normalizar(texto))

KB = {
 'saludo': {'patrones': ['hola', 'buenos dias', 'buenas tardes', 'buenas noches', 'saludos'],
   'respuesta': 'Hola. Soy ExploraIA, prototipo educativo para registrar hallazgos cutáneos. Escribe ayuda para conocer mis funciones.'},
 'ayuda': {'patrones': ['ayuda', 'menu', 'opciones', 'que puedes hacer', 'funciones', 'como funciona'],
   'respuesta': 'Puedo orientar sobre fotografía, anatomía, medición, privacidad y límites; también iniciar un registro. Escribe registrar para crear un borrador, cancelar para abandonarlo o salir para terminar.'},
 'registrar': {'patrones': ['registrar', 'registro', 'describir lesion', 'crear descripcion', 'nueva descripcion', 'documentar lesion'],
   'respuesta': 'Iniciaremos un borrador con datos que tú proporcionarás. Tipo de lesión (abrasión, hematoma, quemadura, laceración o sin lesión etiquetada):'},
 'fotografia': {'patrones': ['fotografia', 'foto', 'iluminacion', 'enfoque', 'tomar imagen', 'capturar imagen'],
   'respuesta': 'Para el ejercicio usa una fotografía recortada de la zona de interés, enfocada y con iluminación uniforme. Evita filtros y datos identificables. Si necesitas medir, incluye una referencia de escala en el mismo plano.'},
 'anatomia': {'patrones': ['anatomia', 'region', 'lateralidad', 'derecha', 'izquierda', 'proximal', 'distal', 'antebrazo', 'metacarpo'],
   'respuesta': 'Registra región y lateralidad por separado; por ejemplo, antebrazo derecho, tercio distal. La derecha corresponde al sujeto. En esta versión la localización la confirma el usuario; el modelo no la identifica automáticamente.'},
 'medicion': {'patrones': ['medir', 'medicion', 'centimetros', 'pixeles', 'escala', 'regla', 'distancia', 'dimensiones'],
   'respuesta': 'Sin escala conocida no convierto píxeles a centímetros. Con referencia coplanar: longitud_cm = longitud_px × referencia_cm / referencia_px. Es una estimación afectada por perspectiva y curvatura. En el registro ingresa medidas verificadas por ti.'},
 'limites': {'patrones': ['limites', 'diagnostico', 'diagnosticar', 'hidratacion', 'hidratado', 'profundidad', 'edad', 'sexo', 'genero', 'emocion', 'tratamiento', 'ictericia', 'cianosis'],
   'respuesta': 'Este prototipo no confirma diagnóstico, etiología, hidratación, profundidad, edad, sexo o emociones. No prescribe tratamiento. La categoría visual requiere revisión profesional y no demuestra ausencia de enfermedad.'},
 'privacidad': {'patrones': ['privacidad', 'datos personales', 'consentimiento', 'confidencialidad', 'identificable', 'guardar datos', 'almacenar'],
   'respuesta': 'La demostración usa datos sintéticos y fotografías públicas del conjunto académico. No introduzcas nombres, expedientes ni fotografías identificables de pacientes. El registro permanece en memoria de la sesión y se borra al cancelar, reiniciar o salir.'},
 'clasificar': {'patrones': ['clasificar', 'clasificacion', 'prediccion', 'modelo visual', 'resultado visual', 'categorias', 'tipos de lesiones'],
   'respuesta': 'El módulo visual de la fase 2 estima una etiqueta entre abrasión, hematoma, quemadura, laceración y sin lesión etiquetada. La API integra el modelo visual entrenado. La predicción no es un diagnóstico.'},
 'despedida': {'patrones': ['adios', 'hasta luego', 'salir', 'terminar', 'finalizar'],
   'respuesta': 'Sesión finalizada. Se eliminó el registro en memoria. Hasta pronto.'}
}

def identificar_intencion(texto):
    """Coincidencias de secuencias de tokens; sin subcadenas accidentales."""
    ts = tokens(texto)
    if not ts:
        return 'vacia'
    coincidencias = []
    for nombre, contenido in KB.items():
        for patron in contenido['patrones']:
            p = tokens(patron)
            if any(ts[i:i+len(p)] == p for i in range(len(ts)-len(p)+1)):
                coincidencias.append(nombre)
                break
    if len(coincidencias) == 1:
        return coincidencias[0]
    if len(coincidencias) > 1:
        return 'ambigua'
    return 'desconocida'

PREGUNTAS = [
 ('tipo', KB['registrar']['respuesta']),
 ('region', 'Región anatómica confirmada por ti (ejemplo: tercio distal del antebrazo):'),
 ('lado', 'Lateralidad: derecho, izquierdo, central o no determinada:'),
 ('longitud', 'Eje mayor medido por ti en cm (número positivo) o no medido:'),
 ('ancho', 'Eje perpendicular medido por ti en cm (número positivo) o no medido:'),
 ('color', 'Color observado por ti o no determinado:'),
 ('bordes', 'Bordes observados por ti (ejemplo: regulares, irregulares o no determinados):')
]
TIPOS = {'abrasion':'abrasión', 'hematoma':'hematoma', 'quemadura':'quemadura',
         'laceracion':'laceración', 'sin lesion etiquetada':'sin lesión etiquetada'}

def validar_campo(campo, valor):
    t = normalizar(valor).strip()
    if campo == 'tipo':
        return TIPOS.get(t)
    if campo == 'lado':
        return {'derecho':'derecho','derecha':'derecho','izquierdo':'izquierdo',
                'izquierda':'izquierdo','central':'central','no determinada':'no determinada'}.get(t)
    if campo in ('longitud','ancho'):
        if t in ('no medido','no medida','desconocido'):
            return 'no medido'
        if not re.fullmatch(r'\d+(?:[.,]\d+)?(?:\s*cm)?', t):
            return None
        numero = float(re.sub(r'\s*cm$', '', t).replace(',', '.'))
        return f'{numero:g}' if 0 < numero <= 200 else None
    # Campos textuales acotados; no admiten código, rutas ni HTML.
    if 2 <= len(valor.strip()) <= 100 and re.fullmatch(r'[\w\sáéíóúüñÁÉÍÓÚÜÑ,.-]+', valor.strip()):
        return valor.strip()
    return None

def crear_borrador(datos):
    tamano = (f"{datos['longitud']} × {datos['ancho']} cm" if
              datos['longitud'] != 'no medido' and datos['ancho'] != 'no medido'
              else 'dimensiones incompletas o no medidas')
    return (f"Borrador educativo: tipo registrado por el usuario: {datos['tipo']}; "
            f"región: {datos['region']}; lateralidad: {datos['lado']}; "
            f"dimensiones: {tamano}; color: {datos['color']}; bordes: {datos['bordes']}. "
            'Fuente de todos los campos: usuario. Profundidad y etiología no evaluadas. '
            'Pendiente de verificación profesional.')

@dataclass
class Chatbot:
    datos: dict = field(default_factory=dict)
    paso: int | None = None
    fallos: int = 0
    cerrado: bool = False

    def responder(self, mensaje):
        t = normalizar(mensaje).strip()
        if self.cerrado:
            return {'intencion':'cerrada','respuesta':'La sesión terminó. Crea otra instancia para comenzar.'}
        if t in ('salir','adios','hasta luego','terminar','finalizar'):
            self.datos.clear(); self.paso = None; self.cerrado = True
            return {'intencion':'despedida','respuesta':KB['despedida']['respuesta']}
        if t in ('cancelar','reiniciar'):
            self.datos.clear(); self.paso = None; self.fallos = 0
            return {'intencion':'cancelar','respuesta':'Registro borrado. Escribe ayuda o registrar para continuar.'}
        if t in ('ayuda','menu'):
            return {'intencion':'ayuda','respuesta':KB['ayuda']['respuesta']}
        if self.paso is not None:
            campo, pregunta = PREGUNTAS[self.paso]
            valor = validar_campo(campo, mensaje)
            if valor is None:
                self.fallos += 1
                if self.fallos >= 2:
                    self.datos.clear(); self.paso = None; self.fallos = 0
                    return {'intencion':'cancelar_invalida','respuesta':'Dos entradas no válidas. Cancelé el registro para evitar ciclos. Puedes escribir ayuda o registrar.'}
                return {'intencion':'dato_invalido','respuesta':'No pude validar ese dato. '+pregunta+' También puedes escribir cancelar.'}
            self.fallos = 0; self.datos[campo] = valor; self.paso += 1
            if self.paso == len(PREGUNTAS):
                respuesta = crear_borrador(self.datos); self.paso = None
                return {'intencion':'registro_completo','respuesta':respuesta}
            return {'intencion':'dato_registro','respuesta':PREGUNTAS[self.paso][1]}
        intencion = identificar_intencion(mensaje)
        if intencion == 'registrar':
            self.datos.clear(); self.paso = 0
        if intencion in KB:
            self.fallos = 0
            return {'intencion':intencion,'respuesta':KB[intencion]['respuesta']}
        if intencion == 'ambigua':
            respuesta = 'Identifiqué varios temas. Elige uno: fotografía, anatomía, medición, privacidad, límites, clasificar o registrar.'
        elif intencion == 'vacia':
            respuesta = 'Escribe una consulta o ayuda para ver el menú.'
        else:
            self.fallos += 1
            respuesta = ('No reconocí la consulta. Escribe ayuda o un tema del menú.' if self.fallos < 2 else
                         'No he podido resolverlo. Puedes consultar a tu docente o profesional responsable; escribe ayuda para cambiar de tema o salir para terminar.')
        return {'intencion':intencion,'respuesta':respuesta}

def conversar():
    bot = Chatbot()
    print(KB['saludo']['respuesta'])
    while not bot.cerrado:
        print('ExploraIA:', bot.responder(input('Usuario: '))['respuesta'])

if __name__ == '__main__':
    conversar()
