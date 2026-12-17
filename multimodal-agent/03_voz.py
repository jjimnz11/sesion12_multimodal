"""Paso 3 · Texto -> voz (TTS) y el loop de voz completo: escucha (Whisper), piensa (llama3.1) y habla (Piper).

    python 03_voz.py              el loop con la nota de voz de ejemplo
    python 03_voz.py --oir        ademas reproduce la respuesta por los altavoces
"""
import sys
import time

from langchain_ollama import ChatOllama

from audio import hablar, reproducir, transcribir

llm = ChatOllama(model="llama3.1", temperature=0)
t0 = time.time()

# 1 · ESCUCHA: la voz del usuario pasa a texto
entrada = transcribir("ejemplos/nota_voz_marta.wav")
print(f"1 · ESCUCHA (Whisper, {entrada['segundos']} s)\n   {entrada['texto']}\n")

# 2 · PIENSA: la respuesta se escribe PARA SER OIDA: frases cortas, sin listas, sin simbolos ni markdown
PROMPT = """Eres el asistente de voz de Nexa Consulting. Contesta a esta nota de voz de una companera.
Tu respuesta se va a LEER EN VOZ ALTA: 2 o 3 frases cortas, sin listas, sin asteriscos ni simbolos,
y escribe los numeros con letras. Repite el problema que cuenta (con sus cifras) para que sepa que lo
has entendido, y dile que lo revisas en el plazo que pide.

NOTA DE VOZ: {texto}"""
t1 = time.time()
respuesta = llm.invoke(PROMPT.format(texto=entrada["texto"])).content.strip()
print(f"2 · PIENSA (llama3.1, {time.time() - t1:.0f} s)\n   {respuesta}\n")

# 3 · HABLA: el texto de la respuesta se convierte en un WAV
r = hablar(respuesta, "salidas/respuesta_voz.wav", motor="piper")
print(f"3 · HABLA (Piper, {r['segundos_generar']} s) -> {r['archivo']} · {r['duracion']} s de audio")
print(f"\nLOOP COMPLETO: {time.time() - t0:.0f} s")

if "--oir" in sys.argv:
    reproducir(r["archivo"])
