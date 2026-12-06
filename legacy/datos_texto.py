"""Corpus de diseño sintético, redactado para este prototipo; sin pacientes.

Por intención: 12 entrenamiento, 4 validación y 4 prueba. Particiones fijadas
antes de entrenar. Las métricas no estiman desempeño clínico ni poblacional.
"""
import csv
from pathlib import Path

EJEMPLOS = {
'saludo': [
 'hola','buen día','buenas tardes','buenas noches','saludos','qué tal',
 'hola asistente','buenos días a todos','hola ExploraIA','te saludo','buenas','hola de nuevo',
 'muy buenos días','qué tal asistente','hola buenas tardes','saludos ExploraIA',
 'hey hola','un saludo para ti','buenas noches asistente','hola cómo estás'],
'ayuda': [
 'necesito ayuda','muéstrame el menú','qué puedes hacer','qué funciones tienes','cómo funciona el asistente',
 'dame las opciones','quiero conocer tus funciones','ayúdame a empezar','qué puedo consultar',
 'enséñame a usar el chatbot','dónde encuentro el menú','lista tus funciones',
 'necesito orientación para usar esto','por dónde comienzo','cuáles son tus opciones','explica el funcionamiento del chatbot',
 'me perdí con los comandos','dime qué solicitudes admites','quiero ver el menú principal','no sé utilizar este asistente'],
'registrar': [
 'quiero registrar una lesión','iniciar registro','crear una descripción','documentar un hallazgo cutáneo',
 'empezar un nuevo registro','quiero describir una lesión','abrir formulario de registro','registrar hallazgos',
 'preparar un borrador descriptivo','inicia la captura de la lesión','crear una nota de descripción','nuevo registro de piel',
 'quiero comenzar la descripción','ayúdame a documentar este hallazgo','vamos a registrar una nueva lesión','abrir captura de hallazgos',
 'generar borrador con mis observaciones','deseo completar el formulario descriptivo','comencemos el registro cutáneo','guardar una descripción estructurada'],
'fotografia': [
 'cómo tomar una fotografía','qué iluminación necesito','la foto está desenfocada','cómo capturar una imagen',
 'puedo usar filtros en la fotografía','cómo enfocar la foto de piel','recomendaciones para fotografiar',
 'cómo evito sombras al fotografiar','qué encuadre uso para la foto','necesito preparar la fotografía',
 'es mejor una imagen nítida','quiero una foto con luz uniforme',
 'cómo preparo la captura de imagen','la fotografía tiene poca luz','debo recortar la foto','orienta el enfoque de la cámara',
 'qué hago si la imagen sale borrosa','conviene iluminar sin sombras','cómo sacar una foto útil','hay reflejos en mi fotografía'],
'anatomia': [
 'cómo registro la región anatómica','qué es lateralidad','diferencia entre proximal y distal','cómo indicar el lado derecho',
 'cómo describir el antebrazo','qué significa tercio distal','qué lado corresponde al sujeto',
 'puedes localizar una región del cuerpo','cómo nombro la zona anatómica','debo poner derecha o izquierda',
 'cómo indico la cara dorsal','qué significa región radial',
 'cómo anoto la localización anatómica','el lado es el de la persona fotografiada','necesito precisar la zona corporal','dónde queda el tercio proximal',
 'cómo registro una lesión en el dorso de la mano','aclara la lateralidad del sujeto','qué significa cara anterior de la pierna','ayúdame a nombrar la región del hallazgo'],
'medicion': [
 'cómo medir la lesión','cómo convertir píxeles a centímetros','necesito una escala para medir','puedes calcular el tamaño',
 'sirve la distancia de la cámara para medir','qué dimensiones debo registrar','cómo medir el eje mayor',
 'cómo usar una regla de referencia','calcular longitud con referencia conocida','qué error produce la perspectiva',
 'cómo medir largo y ancho','necesito conocer las dimensiones en cm',
 'cómo obtengo centímetros desde píxeles','cómo registro el tamaño de la lesión','qué pasa si no tengo escala','explica la fórmula de medición',
 'puedo obtener dimensiones exactas sin referencia','cómo comparar una longitud con la regla','hay curvatura y cambia la medida','quiero registrar el eje perpendicular en centímetros'],
'limites': [
 'cuáles son tus límites','puedes dar un diagnóstico','puedes confirmar hidratación','puedes saber la profundidad',
 'indicas un tratamiento','estimas la edad aparente','puedes inferir el sexo','identificas emociones',
 'puedes diagnosticar con una imagen','confirmas la etiología de la lesión','qué no puede evaluar el sistema',
 'puedes descartar enfermedad','puedes confirmar ictericia','detectas profundidad real','es un diagnóstico definitivo','puedes valorar deshidratación',
 'se puede afirmar que no hay daño profundo','tu clasificación sustituye la exploración física','puedes decir si está bien hidratado','me recetarás algo para esta lesión'],
'privacidad': [
 'cómo protegen la privacidad','puedo subir datos personales','necesito consentimiento','dónde se guardan los datos',
 'se almacena el expediente','puedo incluir nombres de pacientes','la imagen identifica al paciente',
 'cómo mantener confidencialidad','puedo cargar fotografías de pacientes','qué información no debo compartir',
 'se borra mi registro al salir','el conjunto tiene datos personales',
 'cómo evito identificar a una persona','puedo introducir una matrícula de expediente','qué datos se conservan en memoria','qué hago con fotografías identificables',
 'quiero saber cómo se almacena la información','se publica el nombre del paciente','cómo anonimizo las imágenes para el ejercicio','puedo usar imágenes públicas para la demostración'],
'clasificar': [
 'qué categorías tiene el modelo','cómo clasificar una imagen','qué significa la predicción visual','cuáles son las clases de lesiones',
 'cómo interpreto el resultado visual','qué salida produce el clasificador','identifica abrasiones o hematomas',
 'qué representa el puntaje del modelo','puede clasificar quemaduras','qué es la etiqueta normal',
 'el modelo reconoce laceraciones','qué categorías distingue la CNN',
 'qué debo hacer con la etiqueta predicha','la predicción tiene cinco categorías','cómo leer la clasificación visual','puedo ver las clases del modelo',
 'cómo interpretar la salida de la CNN','cuántos tipos distingue el clasificador','el resultado visual necesita revisión','qué significa el puntaje asignado a cada clase'],
'despedida': [
 'adiós','hasta luego','salir','terminar','finalizar','hasta pronto',
 'cerrar la sesión','quiero salir','terminamos por hoy','me despido','nos vemos','fin de la conversación',
 'ya terminé gracias','deseo finalizar la sesión','hasta otra ocasión','cierro la conversación',
 'eso es todo por hoy','puedes terminar la charla','gracias y hasta luego','me voy adiós']
}

FUERA_DOMINIO_VALIDACION = [
 'qué tiempo hará mañana','quiero reservar un hotel','cuánto vale un automóvil','dame una receta de cocina',
 'quién ganó el campeonato','explícame álgebra','quiero pagar mi inscripción','cuál es mi contraseña',
 'recomienda una película','compra un teléfono']
FUERA_DOMINIO_PRUEBA = [
 'cuánto cuesta viajar a Madrid','reproduce una canción','calcula mi hipoteca','resuelve esta ecuación','vendes computadoras']

def construir_corpus(destino='datos/intenciones.csv'):
    destino=Path(destino); destino.parent.mkdir(exist_ok=True,parents=True)
    filas=[]
    for intencion,textos in EJEMPLOS.items():
        assert len(textos)==20
        for i,texto in enumerate(textos):
            filas.append({'id':f'{intencion}_{i:02d}','texto':texto,'intencion':intencion,
                          'particion':'entrenamiento' if i<12 else 'validacion' if i<16 else 'prueba',
                          'origen':'sintetico_redactado_para_prototipo'})
    with destino.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=filas[0]);w.writeheader();w.writerows(filas)
    return filas

if __name__=='__main__':
    construir_corpus()
