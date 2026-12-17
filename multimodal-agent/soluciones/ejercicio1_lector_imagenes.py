"""Ejercicio 1 (basico) · El agente que lee una imagen: salida en un formato FIJO (JSON) y probado con 2 imagenes.

    python soluciones/ejercicio1_lector_imagenes.py
    python soluciones/ejercicio1_lector_imagenes.py ticket mi_ticket.jpg
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision import extraer

# Un formato fijo por tipo de imagen: el modelo rellena huecos, no escribe lo que le parezca
FORMATOS = {
    "ticket": """Es un ticket o recibo. Extrae los datos y responde SOLO con JSON con estas claves:
{"comercio": str, "fecha": "dd/mm/aaaa", "concepto": str, "total": float, "iva_incluido": float,
 "forma_pago": str}. Punto como separador decimal. Si un dato no aparece, null.""",
    "grafico": """Es un grafico. Responde SOLO con JSON con estas claves:
{"titulo": str, "tipo": "barras" | "lineas" | "tarta" | "otro", "unidad": str,
 "valores": [{"etiqueta": str, "valor": number}], "maximo": str, "minimo": str}""",
}
OBLIGATORIAS = {"ticket": ["comercio", "fecha", "total"], "grafico": ["titulo", "valores"]}


def leer(tipo: str, imagen: str) -> dict:
    r = extraer(imagen, prompt=FORMATOS[tipo])
    faltan = [k for k in OBLIGATORIAS[tipo] if r["datos"].get(k) in (None, "", [])]
    return {"imagen": imagen, "tipo": tipo, "segundos": r["segundos"], "datos": r["datos"], "faltan": faltan}


pruebas = [(sys.argv[1], sys.argv[2])] if len(sys.argv) > 2 else [
    ("ticket", "ejemplos/ticket_taxi.jpg"),
    ("grafico", "ejemplos/grafico_formacion.png"),
]
resultados = []
for tipo, imagen in pruebas:
    r = leer(tipo, imagen)
    resultados.append(r)
    print(f"IMAGEN: {imagen}  ·  formato '{tipo}'  ·  {r['segundos']} s")
    print(json.dumps(r["datos"], ensure_ascii=False, indent=1))
    print("  VALIDACION:", "completo" if not r["faltan"] else f"faltan {r['faltan']}", "\n")

Path("salidas").mkdir(exist_ok=True)
Path("salidas/ejercicio1.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
print("Guardado en salidas/ejercicio1.json")
