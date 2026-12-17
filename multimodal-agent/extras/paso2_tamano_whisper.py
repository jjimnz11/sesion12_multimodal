"""Variacion paso 2 · ¿Que modelo de Whisper? tiny, base y small sobre la misma nota de voz, y small con ruido.
Medimos el WER (porcentaje de palabras mal) contra lo que de verdad se dijo, y los segundos."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import soundfile as sf

from audio import transcribir

AUDIO = "ejemplos/nota_voz_marta.wav"
DICHO = ("Hola, soy Marta, de administración. Te dejo una nota de voz rápida. Me ha llegado la factura de "
         "Papelería Central, la del 12 de septiembre. Creo que nos han cobrado de más en los cuadernos con el logo: "
         "pedimos 30 y han facturado 40. ¿Puedes revisarla antes del viernes y decirme si la cargamos al proyecto "
         "de la oficina de Madrid? Gracias.")      # los numeros en cifra: Whisper los escribe asi


def palabras(t: str) -> list:
    return re.findall(r"\w+", t.lower())


def wer(ref: str, hip: str) -> float:
    """Distancia de edicion por palabras / numero de palabras de la referencia."""
    r, h = palabras(ref), palabras(hip)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / len(r)


def con_ruido(ruta: str, nivel: float = 0.08) -> str:
    audio, sr = sf.read(ruta, dtype="float32")
    ruidoso = audio + np.random.default_rng(0).normal(0, nivel, len(audio)).astype(np.float32)
    salida = "salidas/nota_voz_ruido.wav"
    sf.write(salida, np.clip(ruidoso, -1, 1), sr)
    return salida


print(f"{'MODELO':<16}{'TAMANO':>8}{'SEGUNDOS':>10}{'WER':>7}   FRASE CLAVE")
for modelo, tam, audio in [("tiny", "75 MB", AUDIO), ("base", "140 MB", AUDIO), ("small", "460 MB", AUDIO),
                           ("small + ruido", "460 MB", con_ruido(AUDIO))]:
    t = transcribir(audio, modelo=modelo.split()[0])
    clave = re.search(r"pedimos.{0,40}", t["texto"], re.I)
    print(f"{modelo:<16}{tam:>8}{t['segundos']:>10}{wer(DICHO, t['texto']):>7.0%}   "
          f"{clave.group(0) if clave else '(no aparece: ' + t['texto'][100:150] + ')'}")
