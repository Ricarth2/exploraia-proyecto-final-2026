# ExploraIA: aplicación inteligente multimodal
Proyecto final MBIA2602. Tecmilenio. Semana 8.

Ricardo Arturo Mc Donald Hernández. Matrícula 07311584.
Actualización y verificación: 6 de diciembre de 2026.

## Introducción y resumen ejecutivo
ExploraIA es un prototipo académico para practicar el registro de hallazgos cutáneos. Integra conversación en español, clasificación de imágenes y coordinación mediante un agente híbrido. Distingue las estimaciones del modelo de los datos confirmados por el usuario. Su alcance es educativo: no ofrece diagnóstico ni prescribe tratamiento.

Se recuperaron los componentes del avance 2 y se integraron una interfaz Streamlit y una API REST Flask. EfficientNetB0 clasifica cinco categorías visuales; TF-IDF y una SVM lineal reconocen diez intenciones. El chatbot utiliza respuestas controladas y una máquina de estados. El agente decide qué herramienta ejecutar y devuelve respuesta, traza y estado firmado.

Las evaluaciones originales registraron 84/91 aciertos visuales y 30/40 textuales. El chatbot superó 18 conversaciones guionizadas y 66 turnos. En la integración se aprobaron 17 pruebas del núcleo, 12 pruebas del contrato Flask y 31 casos HTTP con servicios reales. Estas evidencias prueban aspectos distintos y no constituyen validación clínica.

## Estado verificable de la entrega
El repositorio está publicado en GitHub. La API y Streamlit se ejecutaron en Colab y fueron accesibles mediante Cloudflare. Se recorrieron desde la web el NLP, la clasificación visual, el registro, la validación de una medida negativa y la cancelación. La demostración grabada dura 389.704 segundos, dentro del intervalo solicitado de 5 a 10 minutos.

La interfaz de Community Cloud sigue pendiente de aceptación de sus términos y publicación. La URL comprobada corresponde al despliegue temporal con túnel, no a Community Cloud. Colab se desconectó durante una pausa y la aplicación se restableció con nuevas URLs; esta incidencia demuestra la limitación de disponibilidad. Canvas muestra Tarea bloqueada: la disponibilidad terminó el 5 de diciembre de 2026 a las 23:59. No se cargaron archivos ni existe recibo; se requiere habilitación de entrega tardía.

El informe presenta problema, arquitectura, módulos, agente, web, API, despliegue, pruebas, análisis, ética, conclusiones, referencias y evidencia visual. Se conservan métricas previas y resultados nuevos en directorios distintos para facilitar su auditoría.
<!-- PAGE -->
# 1. Problema, objetivo, usuarios y alcance
## Problema definido
La descripción de una lesión superficial exige ordenar datos como tipo de hallazgo, región, lateralidad, dimensiones y características observadas. Durante el aprendizaje pueden confundirse la categoría de una imagen, una hipótesis diagnóstica y una observación confirmada. También es frecuente intentar extraer de una fotografía información que depende de palpación, escala física, contexto clínico o identificación anatómica que el modelo no fue entrenado para reconocer.

La formulación inicial se corrige hacia un problema acotado: coordinar una clasificación visual experimental y un registro descriptivo educativo, con procedencia visible de cada dato. Una aplicación que estime hidratación, edad, sexo, etiología o profundidad desde cualquier imagen excedería la evidencia disponible. Estas funciones se excluyen de la implementación y se explican al usuario.

## Objetivo general
Implementar una aplicación web que reciba texto en español e imágenes de demostración, clasifique la intención de la consulta, coordine el chatbot y el modelo visual mediante un agente híbrido y comunique resultados con límites y manejo de errores. La meta de la integración es que todas esas capacidades operen dentro de un mismo flujo, a través de una API REST.

Los usuarios previstos son estudiantes de medicina, docentes y profesionales que revisen ejercicios académicos. El estudiante recibe orientación y practica la captura; el docente verifica las observaciones y discute los errores. El sistema no está diseñado para atención autónoma de pacientes ni para tomar decisiones sobre urgencia o tratamiento.

## Alcance implementado y criterios de aceptación
El alcance visual comprende abrasión, hematoma, quemadura, laceración y sin lesión etiquetada. El texto cubre saludo, ayuda, registro, fotografía, anatomía, medición, límites, privacidad, clasificación y despedida. La región y el lado se capturan como datos del usuario. Las dimensiones solo se registran si el usuario las aporta; no se convierten píxeles a centímetros automáticamente.

La aceptación final requiere abrir una URL pública, enviar una consulta, clasificar una imagen, completar o cancelar un registro, observar la traza del agente y recibir errores comprensibles. También exige pruebas HTTP con modelos reales, un repositorio accesible y un video de 5 a 10 minutos. Los criterios aún no demostrados permanecen abiertos. La presencia del código no acredita por sí sola su cumplimiento operativo.
<!-- PAGE -->
# 2. Arquitectura general y coordinación
La arquitectura separa presentación, transporte, decisiones e inferencia. Streamlit muestra la conversación y captura la imagen. Flask valida el contrato, verifica la clave del servicio y administra estados firmados. El agente organiza la solicitud; los adaptadores encapsulan los modelos. Esta separación permite cambiar una herramienta sin reescribir toda la interfaz.

{{ARCH}}

Figura 1. Arquitectura implementada y topología objetivo. El diagrama representa responsabilidades y flujo. La ejecución comprobada alojó también Streamlit en Colab; Community Cloud queda como paso pendiente. GitHub suministra la fuente a Community Cloud; el túnel conecta ese servidor de presentación con el backend Flask. [1-3]

Una solicitud válida incluye texto, consentimiento para datos de demostración, contexto opcional, imagen codificada y estado previo. El agente prioriza comandos y captura activa; en consultas libres solicita una intención al módulo NLP. Si la intención es clasificar, exige imagen y ejecuta la CNN. Para otras consultas utiliza respuestas controladas o inicia el registro. El resultado conserva intención, respuesta, traza e identificador.

La imagen pasa por memoria y no se escribe a disco en el código de servicio. Los registros operativos contienen tiempos, códigos de estado e identificadores, sin cuerpos de mensajes o imágenes. La clave API se usa desde el servidor Streamlit y no se incorpora al código del navegador. El estado de conversación está firmado y expira; la firma garantiza integridad, no confidencialidad.
<!-- PAGE -->
# 3. Módulo de NLP: preparación y clasificación
El corpus recuperado contiene 200 frases sintéticas distribuidas en diez intenciones. Cada intención aporta 12 ejemplos de entrenamiento, cuatro de validación y cuatro de prueba: 120/40/40 en total. Las particiones están declaradas en el corpus antes del ajuste. No son mensajes históricos de pacientes ni una muestra representativa del lenguaje de una institución.

La preparación convierte el texto a minúsculas, normaliza acentos y extrae tokens mediante una expresión regular. La clasificación estadística elimina palabras funcionales españolas con NLTK y aplica stemming Snowball. Se conservan negaciones y términos relevantes como no, ni, sin, derecho e izquierdo. El objetivo de ese cuidado es evitar borrar distinciones que pueden cambiar el sentido de una consulta. [4]

La representación TF-IDF incorpora unigramas y bigramas. El vocabulario y los pesos se ajustan exclusivamente con entrenamiento. La SVM lineal usa C=1.0, ponderación de clases balanceada y semilla 42. En el avance se registró un vocabulario de 363 características. TF-IDF combina frecuencia de términos y rareza dentro del corpus; LinearSVC aprende fronteras de decisión entre las categorías. [5,6]

## Selección y abstención
El avance seleccionó umbrales con validación, combinando ejemplos del dominio y cinco consultas ajenas al dominio. Se exploraron umbrales de puntaje y de diferencia entre las dos clases con mayor salida. Los valores recuperados fueron puntaje mínimo -0.4 y margen mínimo 0.4. Estos números pertenecen a la función de decisión de la SVM; no son probabilidades.

El servicio reconstruye la SVM con la partición de entrenamiento y conserva los umbrales elegidos en el avance. No reentrena usando prueba ni vuelve a elegir umbrales para mejorar el informe. La reconstrucción debe compararse con las predicciones previas en un entorno con las versiones declaradas antes de dar por validada la equivalencia operacional.

Como ejemplo, “No medir sin escala en antebrazo derecho” conserva la negación y la lateralidad durante el procesamiento. El ejemplo ilustra transformación lingüística, no demuestra comprensión clínica. El clasificador asigna una intención entre categorías pequeñas; no resuelve preguntas abiertas ni produce conocimiento médico nuevo.

La tokenización del chatbot de reglas se implementó con la biblioteca estándar para permitir su prueba sin descargar corpus. La regresión de las 18 conversaciones originales verificó que ese cambio mantiene las salidas esperadas del guion. El clasificador estadístico continúa utilizando NLTK y scikit-learn.
<!-- PAGE -->
# 4. Resultados del clasificador de intenciones
Las métricas siguientes provienen del archivo de evaluación recuperado del avance 2. Esta revisión recalculó la exactitud desde la matriz de confusión y desde las predicciones CSV: ambos métodos produjeron 30 aciertos de 40. La comprobación acredita consistencia documental; no equivale a repetir el entrenamiento o probar la nueva API.

{{TEXT_METRICS}}

La exactitud global fue 75.0%; precisión macro 0.829; sensibilidad macro 0.750 y F1 macro 0.739. Cada clase tiene únicamente cuatro ejemplos de prueba. El F1 macro otorga el mismo peso a cada intención, por lo que ayuda a observar fallas que una medida agregada puede ocultar. Con tan pocos ejemplos por clase, estos valores son inestables y no permiten afirmar desempeño general.

El rechazo por margen dejó una cobertura de 31/40, equivalente a 77.5%. Entre esas 31 consultas aceptadas, 26 fueron correctas: 83.9%. Por tanto, aún existieron cinco aceptaciones incorrectas. No debe presentarse el aumento del acierto entre aceptadas sin mostrar la reducción de cobertura. En las cinco consultas externas de prueba se rechazaron cuatro; una fue aceptada, por lo que la detección fuera de dominio es incompleta.

## Errores y consecuencias para la interfaz
Los errores recuperados incluyen frases de ayuda confundidas con despedida o privacidad. “Qué hago si la imagen sale borrosa” fue asignada a despedida. También aparecieron confusiones entre anatomía, medición y registro cuando las frases comparten verbos como registrar. Estos errores muestran límites del corpus y de una representación léxica con pocos ejemplos.

La interfaz ofrece comandos visibles y una opción de reinicio para recuperar la interacción. Las acciones de control explícitas se atienden mediante reglas antes del modelo. Esto reduce la dependencia del clasificador para acciones básicas, aunque no elimina los errores en consultas libres. La mejora prioritaria es aumentar diversidad y ambigüedad en un corpus revisado por personas, manteniendo una prueba nueva independiente.

Los errores de prueba no se añadieron al entrenamiento. La siguiente evaluación debe reservar usuarios distintos y reportar cobertura y error entre solicitudes aceptadas, evitando ajustar repetidamente sobre estas 40 frases.
<!-- PAGE -->
# 5. Chatbot, estado de diálogo y métricas
El chatbot combina una base de conocimiento de diez temas con un flujo de registro. Las respuestas son plantillas controladas. Los mensajes del usuario se tratan como datos; no se evalúan como código ni se interpretan como instrucciones para modificar las reglas del sistema. Un mensaje que solicite ignorar políticas no cambia las herramientas disponibles.

El registro solicita, en orden, tipo de hallazgo, región, lateralidad, eje mayor, eje perpendicular, color y bordes. Se validan tipos y valores antes de avanzar. Las medidas admiten números positivos de hasta 200 cm o una declaración de no medido. El rango es una barrera de entrada del prototipo, no una regla para determinar plausibilidad clínica. Los campos textuales están acotados y excluyen HTML.

La máquina de estados conserva datos, paso actual, número de fallos y cierre de conversación. Una entrada inválida genera una explicación y permite corregirla; dos fallos consecutivos cancelan el registro para evitar ciclos. Cancelar o reiniciar borra los campos. Salir limpia el registro y cierra la conversación; la web permite comenzar de nuevo borrando la sesión.

## Métricas recuperadas y regresión actual
Las pruebas originales incluyeron 18 conversaciones y 66 turnos con intención esperada. Los archivos recuperados registran 18/18 conversaciones correctas y 66/66 turnos correctos. La limpieza de memoria al salir se verificó en esos guiones. La revisión actual volvió a ejecutar sus secuencias contra el chatbot modificado y obtuvo las mismas intenciones esperadas.

El conjunto contiene saludos, ayuda, preguntas temáticas, consulta vacía, ambigüedad, solicitudes fuera de dominio, un intento de inyección, registros completos, medidas inválidas, cancelación y salida. Los guiones fueron diseñados junto con el sistema: su resultado de 100% indica regresión satisfactoria sobre esos casos, no una tasa de éxito de usuarios reales.

El sondeo exploratorio “se me ve morado aquí” quedó fuera de lo reconocido por las reglas del avance. Esta evidencia documenta una limitación útil: una expresión natural puede no coincidir con los patrones previstos. El módulo estadístico aporta otra ruta de reconocimiento, pero su evaluación tampoco garantiza interpretar esa expresión particular.

No se reportan satisfacción, utilidad clínica, tiempo de tarea ni calidad percibida porque no hubo estudio con usuarios. Las métricas futuras deberán incluir éxito de tarea, abandonos, solicitudes de aclaración y fallos de estado, con una definición previa y una muestra independiente.
<!-- PAGE -->
# 6. Visión por computadora: datos y entrenamiento
El avance utilizó cinco clases de la colección pública rupeshsah/wound, revisión 540a4df51ee02acc927c9379de98f8c64e434aee. La selección produjo 428 imágenes. Solo se emplearon la ruta y el tipo; las descripciones clínicas y la severidad de la colección no se utilizaron como variables predictoras ni como verdad clínica para generar respuestas. La tarjeta declara Apache-2.0, pero su declaración no acredita por sí sola consentimiento o procedencia completa de cada imagen. [7]

Antes de separar datos se calcularon una huella SHA-256 de píxeles y una huella perceptual dHash. El procedimiento excluye copias exactas o etiquetas conflictivas y agrupa imágenes con distancia perceptual de hasta tres bits. La evidencia registra 416 grupos para 428 imágenes y ninguna exclusión exacta. StratifiedGroupKFold separó grupos entre entrenamiento, validación y prueba.

Las particiones recuperadas contienen 253 imágenes de entrenamiento, 84 de validación y 91 de prueba. La revisión comprobó en el manifiesto que sus grupos no se intersectan. Sin embargo, la ausencia de identificadores de paciente impide garantizar independencia por persona o por episodio. El agrupamiento visual reduce un tipo de fuga; no sustituye una separación clínica por sujeto.

## Modelo y preparación de imagen
La base EfficientNetB0 preentrenada en ImageNet permanece congelada. Sobre 1280 características se entrenó una capa densa de 128 unidades, dropout de 0.3 y una salida softmax de cinco clases. EfficientNet propone un equilibrio entre profundidad, anchura y resolución de redes convolucionales; aquí se usa B0 como extractor de características por transferencia. [8]

Las imágenes se orientan con EXIF, convierten a RGB y ajustan a 224 por 224 píxeles con relleno. El modelo de Keras utilizado incluye reescalamiento y recibe valores de 0 a 255. El entrenamiento añadió una vista con rotación y traslación solamente para entrenamiento; validación y prueba no se aumentaron. Se usaron pesos de clase balanceados y Adam con tasa 0.001.

El entrenamiento original corrió hasta 16 épocas. Early stopping seleccionó la época 8 por pérdida de validación. La prueba se evaluó después de esa selección. El archivo .keras recuperado pesa aproximadamente 19 MB y se acompaña de una huella SHA-256 para verificar integridad durante la carga. Esta revisión no reentrenó la CNN.
<!-- PAGE -->
# 7. Resultados visuales e interpretación
La evaluación recuperada contiene 91 imágenes de prueba: 10 abrasiones, 32 hematomas, 18 quemaduras, 18 laceraciones y 13 ejemplos de sin lesión etiquetada. Las predicciones CSV y la matriz coinciden con 84 aciertos y siete errores. La clase mayoritaria aporta 32/91, equivalente a una línea base de 35.2% de exactitud.

{{VISION_METRICS}}

La exactitud del modelo fue 92.3%; precisión macro 0.902; sensibilidad macro 0.914 y F1 macro 0.907. El promedio macro evita que la mayor frecuencia de hematomas domine por completo el resultado. La abrasión mostró el menor F1, con 0.762, y una precisión de 0.727. Las otras cuatro clases presentaron F1 entre 0.914 y 0.963.

{{CONFUSION}}

Tabla. Filas: etiqueta real; columnas: predicción. A: abrasión; H: hematoma; Q: quemadura; L: laceración; S: sin lesión etiquetada. La matriz es una evidencia interna recuperada, no una evaluación clínica prospectiva.

El umbral fijo de 0.60 dejó una cobertura reportada de 84/91, también 92.3%. Esa coincidencia numérica con la exactitud es accidental: cobertura cuenta imágenes con puntaje suficiente, no aciertos. El archivo de métricas no demuestra que todas las predicciones aceptadas sean correctas. La aplicación se abstiene de comunicar una categoría cuando el puntaje queda por debajo del umbral.

La softmax expresa una distribución relativa entre cinco clases y no está calibrada como probabilidad clínica. Tampoco existe una clase universal para cualquier otra imagen. Fotografías de objetos, patologías distintas o cambios de iluminación pueden recibir puntajes altos. Se requieren conjuntos externos, ejemplos ajenos al dominio y evaluación de calibración antes de ampliar el alcance. La etiqueta sin lesión etiquetada no permite afirmar que una persona esté sana.
<!-- PAGE -->
# 8. Arquitectura del agente inteligente
El agente es híbrido: combina respuestas reactivas a controles y estado del diálogo con una decisión deliberada de ruta a partir de la intención. No utiliza un LLM ni una búsqueda de planes abierta. La deliberación es un plan corto y explícito entre herramientas conocidas, adecuado al alcance del certificado y verificable en la traza devuelta.

El entorno observable está formado por texto, imagen opcional, región y lado confirmados, más el estado anterior. Las acciones disponibles son consultar la base de conocimiento, iniciar o continuar registro, pedir imagen, ejecutar visión, abstenerse o solicitar aclaración. El objetivo operativo es responder a la solicitud sin atribuir al modelo datos que provienen del usuario ni ocultar que una herramienta no pudo ejecutarse.

## Política de coordinación
Primero se validan longitud del mensaje y campos del contexto. Si existe un comando explícito o un registro activo, se atiende la máquina de estados. En consultas libres se solicita una predicción al clasificador textual. La clasificación visual solo se ejecuta en la ruta correspondiente y con una imagen presente. Una intención desconocida genera una solicitud de aclaración.

Si se ejecuta visión, el agente recibe categoría, puntaje y bandera de abstención. Por debajo de 0.60 no incorpora una categoría a la respuesta. Si se comunica la estimación, la acompaña de su carácter experimental. La región y la lateralidad aparecen separadas y atribuidas al usuario. Las dimensiones y la profundidad quedan explícitamente fuera de la inferencia visual.

Una traza típica contiene validar_entrada, clasificador_nlp, planificar_clasificar, inferir_vision y comunicar_estimacion. Si falta la imagen, la ruta termina en solicitar_imagen. Si el modelo falla, la excepción llega a la capa API y produce un error 503, sin inventar una clasificación. Las pruebas del núcleo verifican estas rutas con herramientas dobles y etiquetas claramente simuladas para aislamiento.

## Estado y límites de autonomía
El agente no escribe expedientes ni envía mensajes a terceros. El estado se devuelve firmado mediante un token de duración máxima de 30 minutos; la API rechaza tokens alterados o vencidos. La firma no cifra los campos: solo se permiten datos de demostración. En reinicios del backend la clave de firma debe conservarse si se desea continuidad; de lo contrario las sesiones anteriores se invalidan.

El plan permanece acotado y sin ejecución de instrucciones del usuario. Esa restricción permite explicar cada intercambio entre NLP, chatbot y visión, y facilita agregar herramientas futuras mediante adaptadores con contratos y pruebas propias.
<!-- PAGE -->
# 9. Desarrollo web y experiencia de usuario
La interfaz está escrita en Streamlit y se organiza en tres pestañas: conversación e imagen, resultados del avance 2 y cómo usarlo. La primera presenta una zona para archivo y contexto, junto con el área conversacional. La segunda identifica de forma expresa las métricas históricas; la tercera explica comandos y límites. No se presenta un resultado guardado como si fuera una inferencia nueva.

Antes de enviar solicitudes, el usuario confirma que usará datos de demostración no identificables. El cargador admite PNG y JPEG. Una comprobación local limita el archivo a 5 MB y la API vuelve a validar tamaño y formato. Región y lateralidad tienen etiquetas de confirmación humana. Los campos ayudan a practicar descripción, sin sugerir que la red neuronal los dedujo.

La interacción ofrece comandos breves: ayuda, registrar, cancelar y clasificar. El historial muestra roles de usuario y asistente. Después de una respuesta se puede abrir el resultado estructurado y la traza del agente. Los puntajes y las abstenciones se comunican con texto; no se depende solamente de color para distinguir éxito y error. El resultado requiere revisión docente o profesional.

## Manejo de recuperación
La barra lateral permite borrar conversación y registro. El historial visible se acota a los últimos 30 mensajes. Si falta la configuración del servicio, la interfaz informa que aún no está disponible. Si hay un error HTTP, presenta el mensaje legible y un identificador para localizar la operación. Una demora o pérdida de conexión no genera una respuesta de inferencia de reemplazo.

El cliente usa conexiones con tiempo máximo de establecimiento y lectura. La URL del backend procede de configuración del servidor, no de un campo libre del visitante. La clave API permanece en los secretos de Streamlit. En despliegue remoto debe utilizarse HTTPS para el tramo hacia Cloudflare; en desarrollo local se permite loopback HTTP.

## Verificación de la experiencia
Se recorrió la interfaz pública con servicios reales. Una consulta sobre iluminación activó NLP y su respuesta; clasificar sin imagen pidió adjuntarla. Una imagen del conjunto académico produjo laceración con puntaje 0.769. El registro rechazó una medida negativa, aceptó su corrección y se pudo cancelar. El video conserva estas acciones. Aún falta un estudio con estudiantes y una evaluación formal de accesibilidad, satisfacción y tiempos de tarea.

El diseño favorece acciones explícitas y resultados interpretables. La validación de esa intención de diseño requiere observar usuarios y corregir los puntos donde el lenguaje del sistema no coincida con su comprensión del ejercicio.
<!-- PAGE -->
# 10. API REST con Flask
La API se implementa con una fábrica create_app, lo que permite inyectar servicios dobles para pruebas sin sustituirlos en producción. Waitress publica el servicio en 127.0.0.1:5000; el túnel se conecta a ese origen. Flask documenta Waitress como servidor WSGI compatible con Windows. No se usa el servidor de desarrollo con debug para exposición pública. [2]

{{API}}

El punto de entrada de inferencia recibe JSON con text, consent y campos opcionales image_base64, context y state_token. Solo se admiten los campos declarados. El texto debe tener de 1 a 1000 caracteres. El contexto acepta región y lado; se rechazan campos extra para evitar que datos como un diagnóstico se incorporen accidentalmente al borrador.

La imagen codificada se decodifica con validación estricta. El límite HTTP total es de 7 MiB, considerando la expansión base64. El adaptador visual admite como máximo 5 MiB y 16 megapíxeles, con dimensiones mínimas de 32 por 32. Se verifica el contenido real del archivo, no únicamente su extensión. Se atienden archivos corruptos y alertas de descompresión.

La respuesta exitosa incluye intención, respuesta, visual cuando corresponda, contexto del usuario, traza, puntajes NLP, token de estado e identificador. El estado interno se retira del cuerpo y se reemplaza por el token firmado. El consumidor no debe registrar ese token ni incluirlo en capturas, porque puede contener campos descriptivos legibles.

Las rutas de inferencia, disponibilidad y métricas requieren X-API-Key. La clave debe tener al menos 24 caracteres y compararse sin revelar diferencias de tiempo por contenido. Health queda abierto para comprobar vida del proceso, pero no demuestra que los modelos estén cargados. Ready carga los modelos y comprueba integridad del archivo visual.

Las pruebas de contrato escritas cubren autenticación, consentimiento, base64 corrupto, alteración del token, continuidad de estado, ruta visual, modelo no disponible, límites de carga y métricas. Los 12 casos se ejecutaron en Colab y aprobaron en 0.31 segundos. Emplean dobles explícitos; la ejecución HTTP con modelos reales se comprobó por separado con tools/smoke.py.
<!-- PAGE -->
# 11. Monitoreo, errores y protección básica
Cada solicitud recibe un identificador aleatorio y una medición de duración. El registro estructurado contiene identificador, método, estado y milisegundos. No incorpora consultas, nombres de archivo, imágenes, claves API, tokens de sesión o direcciones IP en el log propio de la aplicación. Los proveedores de infraestructura pueden mantener sus propios registros; por eso se restringe la demostración a datos no sensibles.

Las métricas operativas se almacenan en una ventana en memoria de hasta 1000 solicitudes. La ruta protegida devuelve tamaño de ventana, errores con estado 400 o superior y percentiles aproximados p50 y p95. La ventana incluye consultas de salud y errores de cliente, y se reinicia con el proceso. No representa número de usuarios únicos ni una serie histórica de disponibilidad.

## Errores previstos
Los problemas de entrada producen 400; una clave incorrecta, 401; una solicitud demasiado grande, 413; saturación del cupo, 429; una herramienta no disponible, 503; y fallos inesperados, 500. El cliente recibe un mensaje comprensible e identificador, sin trazas internas o secretos. Los errores HTTP se devuelven como JSON para conservar un contrato consistente.

Un semáforo limita a dos las operaciones coordinadas en curso. Si no hay cupo, la API indica Retry-After de tres segundos. La predicción visual utiliza un bloqueo para no ejecutar simultáneamente sobre la misma instancia. Son controles básicos para el prototipo; no equivalen a protección distribuida contra abuso ni a un estudio de capacidad.

La carga perezosa de modelos evita cargar TensorFlow al importar el archivo principal, pero la primera inferencia puede ser más lenta. La ruta ready permite preparar los servicios antes de mostrar la demostración. Si faltan recursos NLTK, dependencias o el archivo del modelo, se comunica indisponibilidad. No se devuelven métricas históricas como sustituto de una predicción fallida.

## Riesgos residuales
La clave API controla acceso entre servidores, pero una web pública todavía puede recibir solicitudes de cualquier visitante. Hacen falta cuotas por origen, alertas y control de acceso según el contexto de uso. El estado firmado protege integridad, no confidencialidad. No hay cifrado de los datos dentro del token ni garantías de eliminación forense al terminar una sesión.

Antes de una exposición sostenida deben ejecutarse pruebas de carga, revisar dependencias y comprobar las políticas de los servicios de alojamiento. En esta versión no se afirma cumplimiento de una norma de seguridad ni adecuación para datos clínicos reales.
<!-- PAGE -->
# 12. Despliegue en la nube y estado operativo
El código se publicó en https://github.com/Ricarth2/exploraia-proyecto-final-2026. Incluye la interfaz, API, adaptadores, agente, corpus, manifiesto, modelo y pruebas. La topología objetivo utiliza GitHub, Streamlit Community Cloud y Cloudflare Tunnel. La publicación en Community Cloud sigue pendiente de aceptar sus términos e iniciar sesión; no se presenta como realizada. [1-3]

## Despliegue efectivamente probado
En Colab se instalaron las dependencias de la API y de Streamlit. El entorno registró Python 3.13.18, TensorFlow 2.21.0, scikit-learn 1.6.1 y NLTK 3.9.1. Waitress escuchó en loopback, se verificaron health y ready y se iniciaron dos túneles desde el binario oficial de Cloudflare: uno para la API y otro para la interfaz Streamlit.

La separación de requirements.txt y requirements-api.txt permite publicar posteriormente la interfaz en Community Cloud sin cargar TensorFlow allí. La clave API se mantiene en configuración privada. El navegador recibe la interfaz y el servidor Streamlit llama a Flask; el visitante no necesita conocer esa clave.

La ejecución inicial aprobó 31 casos HTTP públicos con modelos reales y permitió grabar la demostración. Tras una pausa, Colab cerró el entorno por inactividad. Al reiniciar, Cloudflare devolvió inicialmente un error 429 de aprovisionamiento. Un reintento posterior creó el túnel y se comprobó nuevamente una respuesta NLP desde la interfaz pública.

{{STATUS}}

URL de interfaz comprobada el 6 de diciembre: https://vacation-adjustments-cord-hired.trycloudflare.com

API restaurada: https://scholars-sagem-framed-sample.trycloudflare.com

Estas direcciones son temporales y dejan de responder al terminar sus procesos. No garantizan disponibilidad durante una revisión posterior. La incidencia observada justifica migrar el backend a un proceso persistente con hostname estable, supervisión y alertas. Community Cloud por sí solo no resolverá la caída de la API. [3]
<!-- PAGE -->
# 13. Pruebas funcionales y trazabilidad
La validación distingue evidencia heredada, pruebas nuevas ejecutadas y verificaciones de publicación pendientes. Esta separación evita atribuir a la web una evaluación que se hizo antes de construirla. Los resultados originales se conservaron sin sobrescribirlos; las verificaciones actuales se guardan en resultados_final.

{{TESTS}}

Las 17 pruebas del núcleo finalizaron correctamente con Python 3.12 del entorno de trabajo. Una de ellas contiene 18 subcasos conversacionales originales. Las demás verifican entradas vacías, campos extra, HTML, tipos de contexto, imagen ausente, ruta visual, abstención, indisponibilidad, intención desconocida, prioridad de controles, continuidad de registro, cancelación, inyección, aislamiento entre sesiones, coincidencias de tokens y conversación cerrada.

Las herramientas dobles se identifican como FakeNLP y FakeVision. Sirven para aislar las decisiones del agente y forzar condiciones difíciles de obtener, como un modelo caído o puntaje bajo. No demuestran calidad de la SVM, la CNN, TensorFlow o la red. Los nombres y alcances de estas pruebas se conservan en el reporte JSON.

La auditoría recalculó exactitud desde matrices y CSV y revisó grupos de partición del manifiesto. Los dos pares de fuentes coinciden: 0.750 para texto y 0.9230769 para visión. Se verificó también la ausencia de intersección entre grupos perceptuales de las tres particiones. No se inspeccionaron de nuevo todos los píxeles originales ni se garantizó separación por paciente.

La suite Flask aprobó sus 12 casos con dobles. El script smoke aprobó 31 casos HTTP, tanto en loopback como a través del túnel público: salud, carga real, NLP, visión, estado, errores, autenticación y 20 comandos de ayuda. Los reportes se guardan en smoke_http.json, smoke_public_http.json y pytest_api.txt. La imagen de prueba fue laseration_120.png de la partición de prueba; se verificó la etiqueta laceración y un puntaje aproximado de 0.769.

El recorrido web grabado confirmó consulta libre, solicitud de imagen, inferencia visual real, captura guiada, rechazo de medida negativa y cancelación. Se verificó el archivo WebM mediante su decodificación en navegador: duración 389.704 s, resolución 1600 × 1378 y seis fotogramas en tiempos distintos. El video tiene rótulos explicativos y no contiene narración. No sustituye una evaluación con usuarios ni acredita un alojamiento persistente.
<!-- PAGE -->
# 14. Desempeño, escalabilidad y mantenibilidad
## Desempeño observado y límites
La evidencia anterior permite analizar clasificación: 92.3% visual y 75.0% textual en pruebas internas pequeñas. El entrenamiento visual registró aproximadamente 126.5 segundos totales en un entorno reportado sin GPU. Ese tiempo incluye tareas del procedimiento original y no debe usarse como latencia de inferencia, respuesta web o capacidad del despliegue nuevo.

En la prueba HTTP pública, 20 comandos de ayuda con el servicio caliente tuvieron p50 de 40.7 ms y p95 de 63.9 ms; en loopback fueron 2.28 y 2.40 ms. Miden una ruta de control, no la CNN. El caso visual público tomó aproximadamente 550 ms en esa ejecución. No se midieron CPU, memoria máxima, carga concurrente ni disponibilidad sostenida; una muestra aislada no estima capacidad. La desconexión por inactividad sí evidenció una falla operativa real del alojamiento temporal.

## Escalabilidad
Los puntos con mayor costo previsto son la CNN, su carga inicial y el traslado de imágenes en base64. La codificación aumenta el tamaño de transferencia cerca de un tercio. Los límites de archivo y concurrencia reducen presión sobre un proceso, pero no prueban capacidad para una población de usuarios. Debe ensayarse carga gradual, observar errores 429 y establecer un nivel de servicio antes de crecer.

La separación entre Streamlit y Flask permite aumentar trabajadores del backend sin duplicar la interfaz. Cada proceso puede cargar una copia del modelo y consumir memoria adicional. El estado firmado evita una base de sesiones central, aunque varios procesos deben compartir la clave de firma para aceptar los mismos tokens. Las métricas en memoria son locales a cada proceso y requerirían agregación externa.

El túnel y la sesión temporal representan un límite de disponibilidad independiente del modelo. Un backend persistente, un hostname estable, supervisión del proceso y métricas centralizadas son pasos previos a una demostración de larga duración. No basta con que Community Cloud continúe encendido si la API deja de ser accesible.

## Mantenibilidad
Las responsabilidades se distribuyen en interfaz, API, agente, adaptadores y chatbot. Los modelos tienen archivos y contratos identificados. La huella visual detecta cambios accidentales; el manifiesto del dataset permite revisar particiones. Se preservó el código original en legacy para comparar resultados sin confundir versiones.

El repositorio incluye una configuración de integración continua para pruebas del núcleo y del contrato Flask; dos ejecuciones en GitHub Actions finalizaron correctamente, incluida la del commit 3140266d382e2fa1557eaffab714e2e14d1b02bd. Las dependencias principales de NLP y TensorFlow están especificadas, pero las demás usan intervalos de versión. Antes de una liberación estable se debe producir un archivo de versiones exactas desde un entorno probado y verificar reconstrucción completa.
<!-- PAGE -->
# 15. Consideraciones éticas
El principal riesgo es atribuir significado clínico a una etiqueta visual limitada. Un acierto en una colección pequeña no prueba capacidad de diagnóstico. La interfaz debe mostrar el alcance, la abstención y la procedencia de los campos. La revisión humana es una parte esencial del uso previsto, y no un aviso que permita extender el sistema a decisiones que no fueron evaluadas.

La OMS propone para IA en salud principios relacionados con autonomía, bienestar y seguridad, transparencia, responsabilidad, inclusión y sostenibilidad. En este proyecto se traducen en acciones concretas: participación voluntaria en ejercicios, revisión de resultados, límites visibles, registro de errores, análisis de sesgo y capacidad de retirar o corregir una versión. [9]

## Privacidad y minimización
La demostración utiliza datos no identificables. Se excluyen nombres, expedientes, rostros y fotografías de pacientes. El código de la API no conserva imágenes en disco ni cuerpos de consulta en sus logs. Aun así, la imagen transita por proveedores y el historial permanece en la sesión; no debe afirmarse anonimato o eliminación absoluta. El token firmado contiene estado legible, razón adicional para evitar datos sensibles.

La tarjeta del dataset declara una licencia, pero la disponibilidad pública no resuelve todas las preguntas sobre consentimiento, adquisición, etiquetado y usos permitidos. El repositorio no redistribuye el conjunto de fotografías fuente. La demostración y su fotograma reproducen un único ejemplo académico de prueba, cuya ruta y revisión se registran en runtime_validation.json; no se incorporaron fotografías aportadas por pacientes. Antes de ampliar la investigación se requiere revisar procedencia, permisos y condiciones de cada fuente, así como la pertinencia del uso en el contexto institucional.

## Sesgo, incertidumbre y rendición de cuentas
No hay una caracterización suficiente de fototipos, edades, centros clínicos o dispositivos en las evidencias recuperadas. Por eso no puede concluirse equidad entre subgrupos. La falta de identificadores de paciente también limita la evaluación de fuga. Se necesitan etiquetas y particiones apropiadas, representatividad y reportes de error por grupos pertinentes.

La clase sin lesión etiquetada puede inducir falsa tranquilidad si se interpreta como ausencia de enfermedad. El sistema evita esa equivalencia. Tampoco clasifica urgencia ni recomienda medicamentos. Una softmax alta puede aparecer fuera del dominio; el umbral de 0.60 es una salvaguarda parcial, no una garantía de seguridad.

La documentación identifica asistencia de IA en la integración y redacción. El estudiante debe revisar el código, comprender el funcionamiento y comprobar las reglas de su curso antes de aceptar una declaración de autoría. No se generaron métricas, URLs, capturas o video ficticios para aparentar cumplimiento. Esta transparencia también forma parte de la calidad del proyecto académico.
<!-- PAGE -->
# 16. Conclusiones y plan de mejoras
ExploraIA cuenta con una base previa evaluada y una implementación nueva que conecta chatbot, NLP y visión mediante un agente híbrido. La separación de responsabilidades, las trazas, la validación de entradas y los errores explícitos hacen revisable el flujo de coordinación. Las pruebas del núcleo y la auditoría de evidencias aportan confianza en partes concretas del trabajo.

La calidad visual recuperada supera su línea base mayoritaria dentro de la prueba disponible; el módulo de intenciones presenta un desempeño más limitado y errores que afectan consultas libres. Las conversaciones guionizadas del chatbot se mantienen, pero no sustituyen un estudio de usuarios. La ausencia de validación externa y de independencia por paciente limita cualquier interpretación más amplia.

La integración se ejecutó con dependencias y modelos reales, repositorio publicado, pruebas HTTP, acceso web y video funcional. El cierre completo de la rúbrica requiere aún publicar en Community Cloud y obtener la reapertura de Canvas para cargar y presentar la entrega. La URL temporal no asegura disponibilidad al evaluador; esa limitación permanece explícita y se propone una operación persistente como mejora prioritaria.

{{ROADMAP}}

Para cada mejora se propone un criterio comprobable. Las primeras actividades cierran la entrega; las siguientes mejoran desempeño y operación. La incorporación de datos clínicos reales requeriría una revisión distinta de permisos, gobernanza y validación, antes de modificar el alcance educativo.

La demostración grabada dura seis minutos y treinta segundos. Muestra consulta textual, inferencia visual, registro, cancelación y recuperación de un dato inválido. Los rótulos explican métricas y límites; las tablas y el diagrama completos se consultan en este informe. El guion permanece como apoyo para una presentación oral posterior.

La siguiente revisión debe mantener la trazabilidad: conservar resultados previos, identificar qué pruebas se repiten, registrar el commit y la fecha del despliegue y modificar solo las afirmaciones que tengan evidencia nueva. Así el evaluador puede distinguir capacidades implementadas, capacidades comprobadas y trabajo futuro.
<!-- PAGE -->
# 17. Referencias y localización de evidencias
Las referencias técnicas se consultaron el 5 de diciembre de 2026. Los resultados numéricos se toman de los artefactos recuperados del proyecto, no de resultados publicados de terceros.

[1] Streamlit. Deploy your app on Community Cloud. https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

[2] Pallets. Waitress. Flask Documentation. https://flask.palletsprojects.com/en/stable/deploying/waitress/

[3] Cloudflare. Quick Tunnels. https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/

[4] NLTK. nltk.stem.snowball module. https://www.nltk.org/api/nltk.stem.snowball.html

[5] scikit-learn. TfidfVectorizer. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

[6] scikit-learn. LinearSVC. https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html

[7] rupeshsah. Clinical Wound Image and Description Dataset. Hugging Face. Revisión 540a4df51ee02acc927c9379de98f8c64e434aee. https://huggingface.co/datasets/rupeshsah/wound

[8] Tan, M., y Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. Proceedings of Machine Learning Research, 97, 6105-6114. https://proceedings.mlr.press/v97/tan19a.html

[9] World Health Organization. (2021). Ethics and governance of artificial intelligence for health. https://www.who.int/publications/i/item/9789240029200

## Evidencias del proyecto
El directorio resultados conserva metricas_texto.json, metricas_vision.json, predicciones_texto.csv, predicciones_vision.csv, pruebas_reglas.json, integracion.json y entorno.json. El manifiesto de imágenes está en datos. El modelo visual y su hash están en resultados y model_manifest.json, respectivamente.

La revisión actual genera resultados_final/pruebas_core.json y auditoria_evidencias.json. Los resultados HTTP y de contrato están en smoke_public_http.json, smoke_http.json y pytest_api.txt; las fuentes de prueba están en tests/api_cases.py y tools/smoke.py. La arquitectura editable está en docs/arquitectura.mmd. El procedimiento y guion están en docs/DESPLIEGUE.md y docs/GUION_VIDEO.md. El cuaderno de preparación es ExploraIA_Despliegue.ipynb. deployment_status.json registra URLs comprobadas y los pasos de Community Cloud y Canvas todavía pendientes.
<!-- PAGE -->
# Anexo. Evidencia visual de la demostración
{{EVIDENCE}}

Figura 2. Fotograma real del video a los 145 segundos. La consulta de fotografía, la solicitud de imagen y la respuesta visual pertenecen a la misma sesión de Streamlit. La CNN produjo laceración con puntaje 0.769. Se muestra el aviso de revisión profesional y el origen humano de la lateralidad. La imagen proviene del ejemplo académico laseration_120.png, revisión del dataset citada en [7].

El archivo ExploraIA_Demostracion_Final.webm dura 389.704 segundos. Se decodificaron fotogramas a los 15, 65, 145, 225, 310 y 375 segundos; estos muestran cambios de estado y permiten comprobar que la grabación contiene interacción real. video_validation.json conserva duración y dimensiones verificadas.

Los resultados medidos y sus alcances se conservan en archivos JSON; el fotograma complementa esos registros y no sustituye las pruebas. La grabación corresponde a la ejecución inicial del túnel y la URL restaurada se documenta por separado. No se atribuye la grabación a Community Cloud.
