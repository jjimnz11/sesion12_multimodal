"""Paso 2 · Audio -> texto con Whisper (local y gratis) y el agente responde sobre lo que se dijo.

    python 02_whisper.py                  la nota de voz de ejemplo
    python 02_whisper.py mi_audio.wav     tu propio audio (WAV)
"""
import sys

from langchain_ollama import ChatOllama

from audio import MODELO_WHISPER, transcribir

AUDIO = sys.argv[1] if len(sys.argv) > 1 else "ejemplos/nota_voz_marta.wav"
llm = ChatOllama(model="llama3.1", temperature=0)

# 1 · Transcribir: Whisper convierte la voz en texto (con marcas de tiempo por frase)
t = transcribir(AUDIO)
print(f"1 · TRANSCRIPCION  (Whisper '{MODELO_WHISPER}', {t['segundos']} s)")
for ini, fin, frase in t["segmentos"]:
    print(f"   [{ini:>5.1f}-{fin:>5.1f} s] {frase}")

# 2 · El texto transcrito entra en el agente como cualquier otra pregunta: para el LLM, ya es solo texto
PROMPT = """Eres el asistente de administracion de Nexa Consulting. Te llega esta nota de voz (transcrita).
Resume en espanol: quien habla, que problema cuenta, que te pide y para cuando. Usa 4 vinetas.

NOTA DE VOZ: {texto}"""
print("\n2 · EL AGENTE RESPONDE SOBRE EL AUDIO")
print(llm.invoke(PROMPT.format(texto=t["texto"])).content)
