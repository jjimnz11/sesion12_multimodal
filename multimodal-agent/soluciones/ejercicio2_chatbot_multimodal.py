"""Ejercicio 2 (reto) · Chatbot multimodal con memoria, herramientas y deep research, en un solo grafo.

Diferencia con el paso 5: alli el grafo decidia la ruta con un nodo fijo; aqui el LLM elige HERRAMIENTAS
(ver_imagen, transcribir_audio, calcular, investigar) y la memoria (MemorySaver) guarda la conversacion.

    python soluciones/ejercicio2_chatbot_multimodal.py          la conversacion de ejemplo (4 turnos)
    python soluciones/ejercicio2_chatbot_multimodal.py --chat   prueba tu (adjunta rutas en el mensaje)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from audio import hablar, transcribir
from research import investigar as deep_research
from vision import ver


@tool
def ver_imagen(ruta: str, pregunta: str) -> str:
    """Mira una imagen (foto, factura, grafico...) y responde a una pregunta sobre ella. Usala siempre que el
    usuario adjunte una imagen (.jpg, .png)."""
    return ver(ruta, pregunta + " Copia tambien los numeros que veas.")["texto"]


@tool
def transcribir_audio(ruta: str) -> str:
    """Convierte en texto un audio (.wav) que adjunte el usuario, por ejemplo una nota de voz."""
    return transcribir(ruta)["texto"]


@tool
def calcular(expresion: str) -> str:
    """Hace una cuenta exacta, por ejemplo '40*2.60 - 30*2.60'. Usala para cualquier operacion con numeros."""
    if not set(expresion) <= set("0123456789+-*/()., "):
        return "Solo puedo calcular expresiones con numeros y + - * / ( )"
    return str(round(eval(expresion.replace(",", ".")), 2))


@tool
def investigar(pregunta: str) -> str:
    """Investiga en la web una pregunta compleja o actual (leyes, normativa, precios) y devuelve un informe con
    fuentes. Tarda varios minutos: usala solo si la respuesta no esta en la conversacion."""
    return deep_research(pregunta)["informe"]


HERRAMIENTAS = [ver_imagen, transcribir_audio, calcular, investigar]
llm = ChatOllama(model="llama3.1", temperature=0).bind_tools(HERRAMIENTAS)
SISTEMA = SystemMessage(
    "Eres el asistente de administracion de Nexa Consulting. Respondes en espanol, breve. "
    "Si el usuario adjunta una imagen o un audio, usa la herramienta correspondiente con la ruta exacta. "
    "Para cualquier cuenta usa 'calcular'; nunca calcules de cabeza. "
    "Usa 'investigar' solo para preguntas sobre leyes o datos de fuera de la empresa.")


def agente(estado: MessagesState):
    return {"messages": [llm.invoke([SISTEMA] + estado["messages"])]}


g = StateGraph(MessagesState)
g.add_node("agente", agente)
g.add_node("herramientas", ToolNode(HERRAMIENTAS))
g.add_edge(START, "agente")
g.add_conditional_edges("agente", tools_condition)      # si pide herramientas -> herramientas; si no -> fin
g.add_edge("herramientas", "agente")
chatbot = g.compile(checkpointer=MemorySaver())          # memoria: la conversacion se guarda por thread_id
CONFIG = {"configurable": {"thread_id": "marta"}}


def turno(texto: str) -> str:
    t0 = time.time()
    antes = len(chatbot.get_state(CONFIG).values.get("messages", []))
    r = chatbot.invoke({"messages": [("user", texto)]}, CONFIG)
    usadas = [c["name"] for m in r["messages"][antes:] for c in getattr(m, "tool_calls", [])]
    print(f"TU: {texto}")
    print(f"  herramientas: {', '.join(usadas) or '(ninguna: responde con la memoria)'}  ·  {time.time() - t0:.0f} s")
    print(f"  BOT: {r['messages'][-1].content}\n")
    return r["messages"][-1].content


if "--chat" in sys.argv:
    while (texto := input("Tu: ").strip()):
        turno(texto)
    sys.exit()

turno("Te paso una nota de voz de Marta: ejemplos/nota_voz_marta.wav. ¿Qué me pide?")
turno("Aquí está la factura que dice: ejemplos/factura_papeleria.jpg. ¿Cuántos cuadernos nos han facturado y a qué precio?")
turno("Si solo pedimos 30, ¿cuánto nos han cobrado de más, sin IVA?")
ultima = turno("¿Cuánto tiempo tenemos que guardar esta factura según la ley en España?")
import re
para_oir = re.sub(r"\[\d+\]|https?://\S+|[*#]", "", ultima.split("FUENTES")[0])[:500]   # sin citas, URLs ni markdown
print("VOZ:", hablar(para_oir, "salidas/ejercicio2_respuesta.wav"))
