# Guion para demostración funcional de 6 minutos 30 segundos

**Estado:** guion listo; grabación pendiente. No equivale al video solicitado.

| Tiempo | Acción real en pantalla | Explicación |
|---|---|---|
| 0:00-0:40 | Abrir URL pública; mostrar título y aviso | Problema: practicar descripción de hallazgos cutáneos. Prototipo educativo y supervisado. |
| 0:40-1:25 | Escribir una consulta sobre fotografía y abrir traza | El texto se normaliza, pasa por TF-IDF y SVM cuando no es un comando; el agente decide la ruta y consulta la base de conocimiento. |
| 1:25-2:35 | Cargar imagen autorizada y pedir clasificación | La web envía JSON a Flask; EfficientNetB0 procesa píxeles y devuelve puntajes. Región y lateralidad se atribuyen al usuario. Abrir respuesta estructurada. |
| 2:35-3:35 | Iniciar registrar, completar campos y cancelar | Captura con validación y estado firmado. Mostrar una medida inválida y su corrección. Cancelar limpia el registro. |
| 3:35-4:20 | Pedir clasificación sin imagen; probar archivo inválido por API | Explicar errores recuperables, abstención, respuesta legible e identificador de solicitud. No simular una caída del servicio en producción. |
| 4:20-5:10 | Mostrar métricas y evidencia de pruebas | Visión: 84/91 aciertos; texto: 30/40. Distinguir resultados del avance de las pruebas de la aplicación integrada. Mostrar salida real de smoke_http.json. |
| 5:10-5:55 | Mostrar repositorio, diagrama y despliegue sin secretos | Streamlit en Community Cloud, Flask detrás de Cloudflare Tunnel, componentes separados. Explicar dependencia del backend y vida del túnel. |
| 5:55-6:30 | Volver a la app y mostrar límites | Sesgos, consentimiento, no diagnóstico, puntajes sin calibración. Mejora futura: dataset externo y backend persistente. |

Usa narración propia. Revisa que las pantallas correspondan al sistema funcionando, que el video dure entre 5 y 10 minutos y que no aparezcan claves, pacientes, expedientes ni datos personales de terceros. Guarda un MP4 reproducible y comprueba el acceso del evaluador.
