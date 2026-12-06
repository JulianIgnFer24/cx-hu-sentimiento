import itertools, numpy as np
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")
v = lambda xs: m.encode([f"passage: {x}" for x in xs], normalize_embeddings=True)
distintas = {
 "atencion_personal": "Aspecto relacionado con la calidad y el trato recibido por parte del personal de atención.",
 "limpieza_instalaciones": "Estado de higiene y limpieza de las habitaciones, baños y espacios del hospital.",
 "tiempo_espera": "Tiempo que el paciente espera para ser atendido o recibir un servicio.",
 "gestion_cita": "Aspecto relacionado con la facilidad o dificultad para obtener, confirmar o modificar citas médicas.",
 "comunicacion_informacion": "Claridad y suficiencia de la información que se brinda al paciente sobre su situación.",
 "comida": "Calidad, cantidad y temperatura de la comida servida a los pacientes internados.",
 "estacionamiento": "Disponibilidad y facilidad de estacionamiento en el hospital.",
 "facturacion": "Cobros, facturas y trámites administrativos de pago de la atención.",
 "infraestructura_edilicia": "Estado de conservación del edificio, mobiliario y equipamiento.",
 "competencia_medica": "Conocimiento técnico y acierto clínico de los médicos en el diagnóstico y tratamiento.",
}
sinonimos = [
 ("tiempo_espera","Tiempo que el paciente espera para ser atendido o recibir un servicio.","demora_atencion","Duración de la espera hasta que el paciente es atendido."),
 ("limpieza_instalaciones","Estado de higiene y limpieza de las habitaciones, baños y espacios del hospital.","higiene_habitaciones","Limpieza y condiciones higiénicas de las habitaciones y baños."),
 ("atencion_personal","Aspecto relacionado con la calidad y el trato recibido por parte del personal de atención.","trato_personal","Forma en que el personal del hospital trata a los pacientes."),
 ("gestion_cita","Aspecto relacionado con la facilidad o dificultad para obtener, confirmar o modificar citas médicas.","asignacion_turnos","Proceso para conseguir y programar turnos de atención."),
 ("comida","Calidad, cantidad y temperatura de la comida servida a los pacientes internados.","alimentacion_internacion","Comidas que reciben los pacientes durante la internación."),
 ("comunicacion_informacion","Claridad y suficiencia de la información que se brinda al paciente sobre su situación.","informacion_paciente","Información que se da al paciente y su familia sobre diagnóstico y tratamiento."),
]
E = v([f"{k}: {d}" for k,d in distintas.items()])
neg = [float(E[i]@E[j]) for i,j in itertools.combinations(range(len(E)),2)]
pos = []
for a,da,b,db in sinonimos:
    x,y = v([f"{a}: {da}", f"{b}: {db}"]); pos.append(float(x@y))
print("distintas  min %.3f med %.3f max %.3f"%(min(neg),np.median(neg),max(neg)))
print("sinónimos  min %.3f med %.3f max %.3f"%(min(pos),np.median(pos),max(pos)))
ks=list(distintas); top=sorted(((float(E[i]@E[j]),ks[i],ks[j]) for i,j in itertools.combinations(range(len(E)),2)),reverse=True)[:5]
print(top); print([round(p,3) for p in pos])
for u in (0.88,0.90,0.91,0.92,0.93):
    print(u, "fusiona distintas:", sum(n>=u for n in neg),"/",len(neg)," detecta sinónimos:", sum(p>=u for p in pos),"/",len(pos))
