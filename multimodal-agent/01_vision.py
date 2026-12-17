"""Paso 1 · Vision: pasar una imagen a un modelo multimodal (en local, con Ollama) y sacarle texto y datos.

    python 01_vision.py                      la factura escaneada y el grafico de ejemplo
    python 01_vision.py mi_imagen.jpg        describe tu propia imagen
"""
import json
import sys

from vision import comprobar_factura, extraer, ver

if len(sys.argv) > 1:
    for img in sys.argv[1:]:
        r = ver(img, "Describe esta imagen en español y extrae el texto y los datos que contenga.")
        print(f"IMAGEN: {img}  ({r['segundos']} s)\n{r['texto']}\n")
    sys.exit()

# 1 · Describir: texto libre
FACTURA = "ejemplos/factura_papeleria.jpg"
r = ver(FACTURA, "Describe esta imagen en español en 3 frases: qué es, quién la emite y a quién.")
print(f"1 · DESCRIBIR  ({r['segundos']} s · la imagen son {r['tokens_entrada']} tokens de entrada)\n{r['texto']}\n")

# 2 · Extraer: JSON con un formato fijo, que ya se puede meter en un Excel o en una base de datos
r = extraer(FACTURA)
print(f"2 · EXTRAER A JSON  ({r['segundos']} s)")
d = r["datos"]
for k, v in d.items():              # una linea por campo (y por linea de factura) para leerlo de un vistazo
    if k == "lineas":
        print('   "lineas": [')
        for l in v:
            print("      " + json.dumps(l, ensure_ascii=False))
        print("   ]")
    else:
        print(f'   "{k}": {json.dumps(v, ensure_ascii=False)}')
avisos = comprobar_factura(r["datos"])
print("   COMPROBACION CON CODIGO:", "las cuentas cuadran" if not avisos else "; ".join(avisos), "\n")

# 3 · Leer un grafico: el modelo tiene que 'ver' barras y numeros, no solo letras
r = ver("ejemplos/grafico_formacion.png",
        "Es un gráfico de barras. Dime en español el valor de cada barra y qué departamento tiene más horas.")
print(f"3 · LEER UN GRAFICO  ({r['segundos']} s)\n{r['texto']}")
