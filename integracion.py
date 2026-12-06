"""Orquestación real de texto, CNN y respuesta controlada."""
import json
from pathlib import Path
from chatbot import KB, validar_campo
from texto import predecir_intencion
from vision import predecir_imagen

def responder_multimodal(texto,modelo_texto,metricas_texto,modelo_visual,imagen=None,region=None,lado=None):
    intencion=predecir_intencion(modelo_texto,metricas_texto,texto)
    salida={'entrada_textual':texto,'intencion':intencion,'imagen_procesada':False}
    if intencion=='desconocida':
        salida['respuesta']='No reconozco con suficiente separación esta solicitud. Elige clasificar o ayuda.'
    elif intencion=='clasificar':
        if imagen is None:
            salida['respuesta']='Necesito una imagen del conjunto académico para ejecutar el clasificador.'
        else:
            visual=predecir_imagen(modelo_visual,imagen)
            salida.update({'imagen_procesada':True,'resultado_visual':visual})
            if visual['abstencion']:
                salida['respuesta']='El puntaje visual está por debajo de 0.60. No incorporo una categoría al borrador; solicita revisión de la imagen.'
            else:
                salida['respuesta']=(f"Estimación visual experimental: {visual['categoria']}; puntaje softmax {visual['puntaje']:.3f}. "
                                     'No es un diagnóstico. Requiere verificación profesional.')
            if region:
                validada=validar_campo('region',region)
                if validada:
                    salida['region_aportada_usuario']=validada
                    salida['respuesta']+=f' Región aportada por el usuario: {validada}.'
            if lado:
                validado=validar_campo('lado',lado)
                if validado:
                    salida['lateralidad_aportada_usuario']=validado
                    salida['respuesta']+=f' Lateralidad aportada por el usuario: {validado}.'
            salida['respuesta']+=' Dimensiones y profundidad no evaluadas por el modelo.'
    else:
        salida['respuesta']=KB[intencion]['respuesta']
    return salida

def probar_integracion(modelo_texto,mt,modelo_visual,df,destino='resultados'):
    registros=[]
    for _,fila in df[df.particion=='prueba'].groupby('type').head(1).iterrows():
        salida=responder_multimodal('cómo clasificar una imagen',modelo_texto,mt,modelo_visual,
                  imagen=fila.ruta,region='antebrazo',lado='derecho')
        salida['archivo']=fila.img_path
        salida['region_es_dato_de_prueba_no_etiqueta_anatomica']=True
        registros.append(salida);print(json.dumps(salida,ensure_ascii=False),flush=True)
    registros.append(responder_multimodal('cómo clasificar una imagen',modelo_texto,mt,modelo_visual))
    registros.append(responder_multimodal('calcula mi hipoteca',modelo_texto,mt,modelo_visual))
    Path(destino,'integracion.json').write_text(json.dumps(registros,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(x['imagen_procesada'] for x in registros[:5]),'Revisar intención de clasificación en integración.'
    return registros
