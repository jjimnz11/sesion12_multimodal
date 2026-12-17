"""Variacion paso 3 · Dos motores de voz y un error tipico: leer en voz alta un texto escrito PARA LEER.
Generamos el audio con pyttsx3 (voces de Windows) y con Piper, y lo pasamos otra vez por Whisper
para 'oir' que ha dicho de verdad cada uno."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audio import hablar, transcribir

TEXTOS = {
    "para leer": "**Resumen:** la factura F-2026-0917 suma 692,36 € [1]. Revísala antes del 19/09.",
    "para oír": "La factura de Papelería Central suma seiscientos noventa y dos euros. Revísala antes del viernes.",
}
print(f"{'TEXTO':<11}{'MOTOR':<9}{'GENERAR':>8}{'DURA':>6}   LO QUE SE OYE (transcrito con Whisper)")
for nombre, texto in TEXTOS.items():
    for motor in ("pyttsx3", "piper"):
        r = hablar(texto, f"salidas/voz_{motor}_{nombre.replace(' ', '_').replace('í', 'i')}.wav", motor=motor)
        oido = transcribir(r["archivo"])["texto"]
        print(f"{nombre:<11}{motor:<9}{r['segundos_generar']:>7}s{r['duracion']:>5}s   {oido}")
