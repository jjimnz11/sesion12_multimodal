"""Paso 5 · Todo junto: un agente que ve, oye, investiga y habla.

    percibir (imagen -> vision · audio -> Whisper) -> decidir (¿basta con lo que tengo o hay que investigar?)
        -> responder  |  investigar (el grafo de deep research del paso 4, como un nodo mas)
        -> hablar (si te hablaron, contesta con voz)

    python 05_multimodal_research.py           los tres casos de la clase
    python 05_multimodal_research.py --chat    prueba tu: escribe texto y, si quieres, imagen:ruta o audio:ruta
    python 05_multimodal_research.py --chat --oir    ademas se oye el audio de entrada y la respuesta hablada
"""
import json
import sys
import time
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from audio import hablar, reproducir, transcribir
from research import construir as construir_research
from vision import ver

llm = ChatOllama(model="llama3.1", temperature=0)
juez = ChatOllama(model="llama3.1", temperature=0, format="json")
investigador = construir_research()          # el grafo del paso 4, reutilizado tal cual


class Estado(TypedDict, total=False):
    texto: str              # lo que escribe el usuario (puede venir vacio)
    imagen: str             # ruta de una imagen (opcional)
    audio: str              # ruta de un audio (opcional)
    percibido: str          # todo lo que el agente ha "visto" y "oido", ya como texto
    ruta: str
    respuesta: str
    voz: str
    rastro: list


# ---------------------------------------------------------------- 1 · percibir: todo acaba siendo texto
def percibir(e: Estado) -> Estado:
    partes, rastro = [], []
    if e.get("audio"):
        t = transcribir(e["audio"])
        partes.append(f"NOTA DE VOZ (transcrita): {t['texto']}")
        rastro.append(f"OIR · Whisper ({t['segundos']} s): {t['texto'][:70]}...")
    if e.get("imagen"):
        v = ver(e["imagen"], "Describe esta imagen en español y copia todo el texto y los números que contenga.")
        partes.append(f"IMAGEN ({e['imagen']}): {v['texto']}")
        rastro.append(f"VER · vision ({v['segundos']} s): {v['texto'][:70]}...")
    if e.get("texto"):
        partes.append(f"MENSAJE ESCRITO: {e['texto']}")
    return {"percibido": "\n\n".join(partes), "rastro": rastro}


# ---------------------------------------------------------------- 2 · decidir: ¿responder ya o investigar?
DECIDIR = """Eres el asistente de Nexa Consulting. Mira lo que te han enviado y decide:
- "responder": si se puede contestar con lo que hay (la imagen, el audio, el mensaje).
- "investigar": si hace falta buscar informacion actual en la web (leyes, precios, datos de fuera).
Responde SOLO con JSON: {{"ruta": "responder" | "investigar", "pregunta": "<la pregunta a investigar, si aplica>",
"motivo": "<una frase>"}}

LO QUE TE HAN ENVIADO:
{percibido}"""


def decidir(e: Estado) -> Estado:
    r = json.loads(juez.invoke(DECIDIR.format(percibido=e["percibido"])).content)
    ruta = "investigar" if r.get("ruta") == "investigar" else "responder"
    return {"ruta": ruta, "texto": r.get("pregunta") or e.get("texto", ""),
            "rastro": e["rastro"] + [f"DECIDIR · {ruta.upper()}: {r.get('motivo', '')}"]}


# ---------------------------------------------------------------- 3a · responder con lo percibido
RESPONDER = """Eres el asistente de administracion de Nexa Consulting. Responde en espanol a lo que te piden,
usando SOLO lo que te han enviado. Si hay una imagen y un audio, crúzalos: comprueba si lo que se dice en el
audio cuadra con lo que se ve en la imagen, con cifras. Maximo 5 frases.

LO QUE TE HAN ENVIADO:
{percibido}"""


def responder(e: Estado) -> Estado:
    return {"respuesta": llm.invoke(RESPONDER.format(percibido=e["percibido"])).content.strip()}


# ---------------------------------------------------------------- 3b · investigar: el deep research como un nodo
def investigar(e: Estado) -> Estado:
    r = investigador.invoke({"pregunta": e["texto"]})
    return {"respuesta": r["informe"],
            "rastro": e["rastro"] + [f"INVESTIGAR · {len(r['fuentes'])} fuentes, {r['vueltas']} vueltas"]}


# ---------------------------------------------------------------- 4 · hablar: si te hablaron, contesta con voz
RESUMIR_VOZ = """Resume esta respuesta para decirla en voz alta: 2 frases cortas, sin listas, sin simbolos,
sin URLs ni corchetes, numeros con letras.

RESPUESTA: {respuesta}"""


def hablar_nodo(e: Estado) -> Estado:
    if not e.get("audio"):
        return {}
    guion = llm.invoke(RESUMIR_VOZ.format(respuesta=e["respuesta"])).content.strip()
    r = hablar(guion, "salidas/respuesta_agente.wav")
    return {"voz": r["archivo"], "rastro": e["rastro"] + [f"HABLAR · Piper: {r['duracion']} s de audio -> {r['archivo']}"]}


def construir():
    g = StateGraph(Estado)
    g.add_node("percibir", percibir)
    g.add_node("decidir", decidir)
    g.add_node("responder", responder)
    g.add_node("investigar", investigar)
    g.add_node("hablar", hablar_nodo)
    g.add_edge(START, "percibir")
    g.add_edge("percibir", "decidir")
    g.add_conditional_edges("decidir", lambda e: e["ruta"], {"responder": "responder", "investigar": "investigar"})
    g.add_edge("responder", "hablar")
    g.add_edge("investigar", "hablar")
    g.add_edge("hablar", END)
    return g.compile()


agente = construir()


OIR = "--oir" in sys.argv       # reproduce por los altavoces el audio de entrada y la respuesta hablada


def mostrar(entrada: dict):
    if OIR and entrada.get("audio"):
        reproducir(entrada["audio"])
    t0 = time.time()
    r = agente.invoke(entrada)
    for linea in r["rastro"]:
        print(f"  {linea}")
    print(f"  RESPUESTA ({time.time() - t0:.0f} s):\n{r['respuesta']}\n")
    if OIR and r.get("voz"):
        reproducir(r["voz"])


if "--chat" in sys.argv:
    while (linea := input("Tu: ").strip()):
        entrada = {"texto": ""}
        for trozo in linea.split():
            if trozo.startswith(("imagen:", "audio:")):
                clave, ruta = trozo.split(":", 1)
                entrada[clave] = ruta
            else:
                entrada["texto"] += trozo + " "
        mostrar(entrada)
    sys.exit()

CASOS = [
    ("1 · AUDIO + IMAGEN: la nota de voz de Marta y la factura",
     {"audio": "ejemplos/nota_voz_marta.wav", "imagen": "ejemplos/factura_papeleria.jpg"}),
    ("2 · IMAGEN + TEXTO: el grafico",
     {"imagen": "ejemplos/grafico_formacion.png", "texto": "¿Qué departamento se ha formado menos y cuántas horas?"}),
]
# Un tercer caso que lleva a la ruta INVESTIGAR (varios minutos en CPU; pruebalo con --chat):
#   ¿Cuánto tiempo tiene que guardar una empresa en España sus facturas según la ley?
for titulo, entrada in CASOS:
    print(titulo)
    mostrar(entrada)

agente.get_graph(xray=True).draw_mermaid_png(output_file_path="grafo_agente.png", max_retries=5)
print("Diagrama del agente guardado en grafo_agente.png")
