"""NLTK + TF-IDF + SVM; ajuste en entrenamiento y umbral en validación."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SpanishStemmer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from chatbot import normalizar, tokens, KB
from datos_texto import construir_corpus, FUERA_DOMINIO_VALIDACION, FUERA_DOMINIO_PRUEBA

STEMMER=SpanishStemmer()
STOP=None

def preparar_stopwords():
    global STOP
    try:
        palabras=stopwords.words('spanish')
    except LookupError:
        nltk.download('stopwords',quiet=True,raise_on_error=True)
        palabras=stopwords.words('spanish')
    # Preservar negaciones y lateralidad evita borrar información del dominio.
    STOP={normalizar(x) for x in palabras}-{'no','ni','sin','derecho','izquierdo'}

def preprocesar(texto):
    if STOP is None:
        preparar_stopwords()
    return [STEMMER.stem(t) for t in tokens(texto) if t not in STOP]

def puntajes(modelo,textos):
    m=np.asarray(modelo.decision_function(textos))
    orden=np.sort(m,axis=1)
    return m.max(axis=1), orden[:,-1]-orden[:,-2]

def evaluar_clasificacion(y,pred,etiquetas):
    return {'accuracy':float(accuracy_score(y,pred)),
            'precision_macro':float(classification_report(y,pred,output_dict=True,zero_division=0)['macro avg']['precision']),
            'recall_macro':float(classification_report(y,pred,output_dict=True,zero_division=0)['macro avg']['recall']),
            'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
            'reporte':classification_report(y,pred,labels=etiquetas,output_dict=True,zero_division=0),
            'matriz':confusion_matrix(y,pred,labels=etiquetas).tolist(),'etiquetas':list(etiquetas)}

def entrenar_texto(destino='resultados'):
    destino=Path(destino);destino.mkdir(exist_ok=True,parents=True)
    preparar_stopwords(); construir_corpus()
    df=pd.read_csv('datos/intenciones.csv'); assert df['texto'].map(normalizar).is_unique
    tr=df[df.particion=='entrenamiento']; va=df[df.particion=='validacion']; te=df[df.particion=='prueba']
    modelo=Pipeline([('tfidf',TfidfVectorizer(tokenizer=preprocesar,token_pattern=None,lowercase=False,ngram_range=(1,2))),
                     ('svm',LinearSVC(C=1.0,class_weight='balanced',random_state=42))])
    modelo.fit(tr.texto,tr.intencion)
    vpred=modelo.predict(va.texto); vtop,vmargen=puntajes(modelo,va.texto)
    otop,omargen=puntajes(modelo,FUERA_DOMINIO_VALIDACION)
    # Criterio declarado: maximizar aciertos/abstenciones en validación combinada.
    candidatos=[]
    for a in [-0.4,-0.2,0.0,0.2,0.4]:
        for b in [0.0,0.1,0.2,0.3,0.4]:
            aceptar=(vtop>=a)&(vmargen>=b)
            correctas=int(((vpred==va.intencion.to_numpy())&aceptar).sum())
            rechazo_ood=int((~((otop>=a)&(omargen>=b))).sum())
            candidatos.append(((correctas+rechazo_ood)/(len(va)+len(otop)),a,b))
    _,min_score,min_margin=max(candidatos,key=lambda t:(t[0],t[1],t[2]))
    etiquetas=sorted(df.intencion.unique()); pred=modelo.predict(te.texto)
    r=evaluar_clasificacion(te.intencion,pred,etiquetas)
    top,margin=puntajes(modelo,te.texto); aceptar=(top>=min_score)&(margin>=min_margin)
    otest,omtest=puntajes(modelo,FUERA_DOMINIO_PRUEBA)
    r.update({'n_entrenamiento':len(tr),'n_validacion':len(va),'n_prueba':len(te),
              'vocabulario':len(modelo['tfidf'].vocabulary_),
              'umbral_score':min_score,'umbral_margen':min_margin,
              'cobertura_prueba':float(aceptar.mean()),
              'acierto_entre_aceptadas':float((pred[aceptar]==te.intencion.to_numpy()[aceptar]).mean()) if aceptar.any() else None,
              'rechazo_fuera_dominio_prueba':int((~((otest>=min_score)&(omtest>=min_margin))).sum()),
              'n_fuera_dominio_prueba':len(otest),
              'errores':[{'texto':x,'real':y,'predicha':z} for x,y,z in zip(te.texto,te.intencion,pred) if y!=z],
              'preprocesamiento_ejemplo':{'entrada':'No medir sin escala en antebrazo derecho',
                    'normalizada':normalizar('No medir sin escala en antebrazo derecho'),
                    'tokens':tokens('No medir sin escala en antebrazo derecho'),
                    'salida':preprocesar('No medir sin escala en antebrazo derecho')}})
    (destino/'metricas_texto.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame({'texto':te.texto,'real':te.intencion,'predicha':pred,'aceptada':aceptar}).to_csv(destino/'predicciones_texto.csv',index=False)
    print('TEXTO:',{k:r[k] for k in ['accuracy','precision_macro','recall_macro','f1_macro','cobertura_prueba']})
    print(classification_report(te.intencion,pred,zero_division=0))
    print('Errores:',r['errores']); print('Umbrales:',min_score,min_margin)
    return modelo,r

def predecir_intencion(modelo,metricas,texto):
    s,m=puntajes(modelo,[texto]); pred=modelo.predict([texto])[0]
    if s[0]<metricas['umbral_score'] or m[0]<metricas['umbral_margen']:
        return 'desconocida'
    return str(pred)
