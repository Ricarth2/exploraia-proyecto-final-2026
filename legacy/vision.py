"""Clasificación visual experimental. No interpreta las descripciones del dataset.

EfficientNetB0 preentrenada en ImageNet, congelada; cabeza entrenada con
features originales y una vista geométrica aumentada solo en entrenamiento.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

REPO='rupeshsah/wound'
REVISION='540a4df51ee02acc927c9379de98f8c64e434aee'
NOMBRES={'Abrasion':'abrasión','Bruises':'hematoma','Burn':'quemadura',
         'Laceration':'laceración','Normal':'sin lesión etiquetada'}
CLASES=sorted(NOMBRES)
SEMILLA=42

def configurar():
    tf.keras.utils.set_random_seed(SEMILLA)
    try:
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(2)
    except RuntimeError:
        pass
    return {'tensorflow':tf.__version__,'gpu':len(tf.config.list_physical_devices('GPU')),
            'arquitectura':'EfficientNetB0','pesos_base':'ImageNet','revision_dataset':REVISION}

def descargar_datos(base='datos/imagenes'):
    base=Path(base);base.mkdir(exist_ok=True,parents=True)
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/metadata.csv'
    r=requests.get(url,timeout=60);r.raise_for_status()
    import io
    meta=pd.read_csv(io.StringIO(r.text)); df=meta[meta.type.isin(CLASES)].copy().reset_index(drop=True)
    assert len(df)==428, 'El conjunto cambió; revisar revisión y selección.'
    df=df[['img_path','type']].copy() # No usar captions ni severidad como verdad clínica.
    def obtener(nombre):
        if Path(nombre).name!=nombre or not nombre.lower().endswith('.png'):
            raise ValueError('Nombre de imagen no válido')
        p=base/nombre
        if not p.exists():
            for intento in range(3):
                try:
                    respuesta=requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/images/{nombre}',timeout=60)
                    respuesta.raise_for_status();p.write_bytes(respuesta.content);break
                except requests.RequestException:
                    if intento==2: raise
                    time.sleep(1+intento)
        with Image.open(p) as im: im.verify()
        return str(p)
    with ThreadPoolExecutor(max_workers=6) as ex:
        df['ruta']=list(ex.map(obtener,df.img_path))
    print('Imágenes descargadas:',len(df),df.type.value_counts().to_dict(),flush=True)
    return df

def huellas(ruta):
    with Image.open(ruta) as original:
        im=ImageOps.exif_transpose(original).convert('RGB')
        exacta=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
        a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
        bits=(a[:,1:]>a[:,:-1]).reshape(-1)
        dhash=sum(int(bit)<<i for i,bit in enumerate(bits))
    return exacta,dhash

def preparar_particiones(df):
    df=df.copy(); h=[huellas(p) for p in df.ruta]
    df['sha256_pixeles']=[x[0] for x in h];df['dhash']=[x[1] for x in h]
    n_original=len(df)
    # Eliminar copias exactas; los casi duplicados se mantienen en el mismo grupo.
    conflicto=df.groupby('sha256_pixeles').type.nunique()
    conflictivas=set(conflicto[conflicto>1].index)
    df=df[~df.sha256_pixeles.isin(conflictivas)].drop_duplicates('sha256_pixeles').reset_index(drop=True)
    padres=list(range(len(df)))
    def raiz(a):
        while padres[a]!=a:
            padres[a]=padres[padres[a]];a=padres[a]
        return a
    for i in range(len(df)):
        for j in range(i):
            if (int(df.at[i,'dhash'])^int(df.at[j,'dhash'])).bit_count()<=3:
                padres[raiz(i)]=raiz(j)
    df['grupo']=[raiz(i) for i in range(len(df))]
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMILLA)
    df['fold']=-1
    for fold,(_,ix) in enumerate(cv.split(df,df.type,df.grupo)):
        df.loc[ix,'fold']=fold
    df['particion']=np.where(df.fold==0,'prueba',np.where(df.fold==1,'validacion','entrenamiento'))
    for a,b in [('entrenamiento','validacion'),('entrenamiento','prueba'),('validacion','prueba')]:
        assert set(df[df.particion==a].grupo).isdisjoint(df[df.particion==b].grupo)
    for s in ('entrenamiento','validacion','prueba'):
        assert set(df[df.particion==s].type)==set(CLASES),f'Faltan clases en {s}; revisar grupos.'
    info={'imagenes_originales':n_original,'imagenes_utilizadas':len(df),
          'copias_exactas_o_conflictos_excluidos':n_original-len(df),'grupos_perceptuales':int(df.grupo.nunique()),
          'umbral_dhash':3,'particiones':pd.crosstab(df.type,df.particion).to_dict()}
    Path('datos').mkdir(exist_ok=True);df.to_csv('datos/manifiesto_imagenes.csv',index=False)
    print('Particiones:',info,flush=True)
    return df,info

def cargar_array(rutas):
    arrays=[]
    for p in rutas:
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im=ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
            arrays.append(np.asarray(im,dtype=np.float32))
    return np.stack(arrays)

def dataset_tensor(x,y=None,batch=16,shuffle=False):
    ds=tf.data.Dataset.from_tensor_slices(x if y is None else (x,y))
    if shuffle: ds=ds.shuffle(len(x),seed=SEMILLA,reshuffle_each_iteration=True)
    op=tf.data.Options();op.threading.private_threadpool_size=2
    return ds.batch(batch).with_options(op).prefetch(1)

def entrenar_vision(destino='resultados'):
    destino=Path(destino);destino.mkdir(exist_ok=True,parents=True)
    configuracion=configurar();inicio=time.time()
    df,info=preparar_particiones(descargar_datos())
    base=tf.keras.applications.EfficientNetB0(include_top=False,weights='imagenet',pooling='avg',input_shape=(224,224,3))
    base.trainable=False
    conjuntos={s:df[df.particion==s].copy() for s in ('entrenamiento','validacion','prueba')}
    xs={s:cargar_array(d.ruta) for s,d in conjuntos.items()}
    ys={s:np.array([CLASES.index(t) for t in d.type]) for s,d in conjuntos.items()}
    # EfficientNet de Keras ya incluye Rescaling; recibe valores en [0,255].
    features={s:base.predict(dataset_tensor(x),verbose=0) for s,x in xs.items()}
    aug=tf.keras.Sequential([tf.keras.layers.RandomRotation(.04,fill_mode='reflect',seed=SEMILLA),
                             tf.keras.layers.RandomTranslation(.03,.03,fill_mode='reflect',seed=SEMILLA+1)])
    x_aug=aug(xs['entrenamiento'],training=True).numpy()
    f_aug=base.predict(dataset_tensor(x_aug),verbose=0)
    ftr=np.concatenate([features['entrenamiento'],f_aug]); ytr=np.tile(ys['entrenamiento'],2)
    cabeza=tf.keras.Sequential([tf.keras.layers.Input((1280,)),tf.keras.layers.Dense(128,activation='relu'),
            tf.keras.layers.Dropout(.3,seed=SEMILLA),tf.keras.layers.Dense(len(CLASES),activation='softmax')],name='cabeza_exploraia')
    cabeza.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    pesos=compute_class_weight(class_weight='balanced',classes=np.arange(len(CLASES)),y=ys['entrenamiento'])
    historia=cabeza.fit(dataset_tensor(ftr,ytr,batch=32,shuffle=True),
             validation_data=dataset_tensor(features['validacion'],ys['validacion'],batch=32),
             epochs=60,class_weight=dict(enumerate(pesos)),verbose=2,
             callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=8,restore_best_weights=True)])
    # Prueba se evalúa una vez, después de seleccionar por val_loss.
    probabilidades=cabeza.predict(dataset_tensor(features['prueba']),verbose=0)
    pred=probabilidades.argmax(axis=1); y=ys['prueba']; nombres=[NOMBRES[c] for c in CLASES]
    reporte=classification_report(y,pred,labels=list(range(len(CLASES))),target_names=nombres,output_dict=True,zero_division=0)
    r={**configuracion,**info,'accuracy':float(accuracy_score(y,pred)),
       'precision_macro':float(reporte['macro avg']['precision']),'recall_macro':float(reporte['macro avg']['recall']),
       'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
       'matriz':confusion_matrix(y,pred,labels=np.arange(len(CLASES))).tolist(),'etiquetas':nombres,
       'reporte':reporte,'epocas_ejecutadas':len(historia.history['loss']),
       'epoca_mejor_validacion':int(np.argmin(historia.history['val_loss'])+1),
       'historia':{k:[float(x) for x in v] for k,v in historia.history.items()},
       'segundos_totales':time.time()-inicio,'n_prueba':len(y),
       'baseline_mayoritaria':float(max(Counter(y).values())/len(y)),
       'cobertura_puntaje_060':float((probabilidades.max(axis=1)>=.60).mean()),
       'no_hay_identificadores_de_paciente':True}
    matriz_df=pd.DataFrame({'archivo':conjuntos['prueba'].img_path,'real':[nombres[i] for i in y],
                 'predicha':[nombres[i] for i in pred],'puntaje':probabilidades.max(axis=1)})
    matriz_df.to_csv(destino/'predicciones_vision.csv',index=False)
    (destino/'metricas_vision.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    modelo=tf.keras.Model(base.input,cabeza(base.output),name='exploraia_efficientnetb0')
    modelo.save(destino/'exploraia_visual.keras')
    print('VISION:',{k:r[k] for k in ['accuracy','precision_macro','recall_macro','f1_macro','n_prueba']},flush=True)
    print(classification_report(y,pred,target_names=nombres,zero_division=0),flush=True)
    return modelo,r,df

def predecir_imagen(modelo,ruta):
    probs=modelo.predict(dataset_tensor(cargar_array([ruta])),verbose=0)[0]
    i=int(np.argmax(probs));puntaje=float(probs[i])
    return {'categoria':NOMBRES[CLASES[i]],'puntaje':puntaje,'abstencion':puntaje<.60,
            'advertencia':'Puntaje softmax no calibrado; no equivale a probabilidad clínica.'}
