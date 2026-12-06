# Plan de mejoras futuras

| Prioridad | Acción | Validación de cierre |
|---|---|---|
| P0 | Publicar interfaz en Community Cloud | URL propia y recorrido con imagen, NLP y registro |
| P0 | Mantener backend persistente y túnel estable | Reinicio supervisado, hostname estable y prueba de disponibilidad |
| P1 | Ampliar corpus NLP con expresiones reales revisadas | Prueba independiente; F1, cobertura, error aceptado y rechazo OOD |
| P1 | Validar imágenes externas y separar por paciente | Informe por clases y subgrupos, sin ajuste sobre prueba |
| P1 | Probar concurrencia y recursos | Latencia por ruta, memoria, errores y umbral de saturación |
| P2 | Calibrar incertidumbre y detectar fuera de dominio | Curvas de calibración y evaluación con imágenes ajenas |
| P2 | Evaluar usabilidad y accesibilidad | Éxito de tarea, abandonos y revisión con estudiantes |
| P2 | Fijar dependencias y automatizar despliegue | Reconstrucción desde cero y pruebas en cada cambio |

Responsable académico: autor del proyecto. Antes de incorporar datos clínicos identificables, revisar permisos, gobernanza y alcance con la institución. Los resultados actuales no justifican uso clínico autónomo.
