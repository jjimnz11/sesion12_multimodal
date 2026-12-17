"""Deep research con LangGraph: planificar -> buscar -> evaluar (¿falta info?) -> sintetizar con citas."""
import json
import re
import time
from datetime import date
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

llm = ChatOllama(model="llama3.1", temperature=0)
juez = ChatOllama(model="llama3.1", temperature=0, format="json")     # el mismo, obligado a contestar JSON
MAX_VUELTAS = 2          # como mucho 2 rondas de busqueda: sin tope, el bucle podria no acabar nunca


class Estado(TypedDict, total=False):
    pregunta: str
    pendientes: list        # subpreguntas que faltan por buscar
    hechas: list            # subpreguntas ya buscadas
    fuentes: list           # [{id, url, titulo, texto, subpregunta}]
    vueltas: int
    informe: str
    rastro: list            # lo que ha ido decidiendo el grafo (para ensenarlo en clase)
    llamadas_llm: int


def hoy() -> str:
    return date.today().strftime("%d/%m/%Y")


# ---------------------------------------------------------------- 1 · planificar
PLANIFICAR = """Eres un investigador. Descompon la PREGUNTA en entre 3 y 4 subpreguntas concretas que se puedan
buscar en la web por separado y que, juntas, permitan responderla entera. Escribelas como consultas de buscador,
en espanol, con el pais (Espana) y el ano si el dato cambia con el tiempo. Hoy es {hoy}.
Responde SOLO con JSON: {{"subpreguntas": ["...", "..."]}}

PREGUNTA: {pregunta}"""


def planificar(e: Estado) -> Estado:
    r = json.loads(juez.invoke(PLANIFICAR.format(pregunta=e["pregunta"], hoy=hoy())).content)
    subs = [s for s in r.get("subpreguntas", []) if isinstance(s, str)][:4] or [e["pregunta"]]
    return {"pendientes": subs, "hechas": [], "fuentes": [], "vueltas": 0, "llamadas_llm": 1,
            "rastro": [f"PLAN · {len(subs)} subpreguntas"] + [f"   - {s}" for s in subs]}


# ---------------------------------------------------------------- 2 · buscar (DuckDuckGo, gratis y sin API key)
def buscar_web(consulta: str, n: int = 4) -> list:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException
    try:
        return DDGS().text(consulta, region="es-es", max_results=n)
    except DDGSException:           # "No results" o demasiadas busquedas seguidas: seguimos con lo que haya
        return []


def buscar(e: Estado) -> Estado:
    fuentes, vistas, rastro = list(e["fuentes"]), {f["url"] for f in e["fuentes"]}, []
    for sub in e["pendientes"]:
        nuevos = 0
        for r in buscar_web(sub):
            if r["href"] in vistas:                  # la misma web para dos subpreguntas: una sola fuente
                continue
            vistas.add(r["href"])
            fuentes.append({"id": len(fuentes) + 1, "url": r["href"], "titulo": r["title"],
                            "texto": r["body"], "subpregunta": sub})
            nuevos += 1
        rastro.append(f"BUSCAR · '{sub}' -> {nuevos} fuentes nuevas")
        time.sleep(1)                                # DuckDuckGo corta si le lanzas muchas busquedas seguidas
    return {"fuentes": fuentes, "hechas": e["hechas"] + e["pendientes"], "pendientes": [],
            "vueltas": e["vueltas"] + 1, "rastro": e["rastro"] + rastro}


# ---------------------------------------------------------------- 3 · evaluar: ¿falta informacion?
# Primera version: "¿puedes responder la PREGUNTA entera?". llama3.1 contestaba "suficiente" a la primera y el
# bucle no salia nunca. Ahora revisa parte por parte y exige datos concretos.
EVALUAR = """Eres un investigador exigente revisando tus notas. Divide la PREGUNTA en sus partes y, para CADA parte,
comprueba si las FUENTES dan un dato concreto (una cifra, un articulo de ley, una fecha).
NO es suficiente si alguna parte solo tiene frases generales, o si las fuentes dan cifras distintas para lo mismo.
En ese caso propone como mucho 2 busquedas nuevas (distintas de las ya hechas) para esa parte.
Responde SOLO con JSON: {{"suficiente": true/false, "falta": "<que falta, o vacio>", "nuevas": ["..."]}}

PREGUNTA: {pregunta}
BUSQUEDAS YA HECHAS: {hechas}
FUENTES:
{fuentes}"""


def formatear(fuentes: list, max_chars: int = 350) -> str:
    return "\n".join(f"[{f['id']}] {f['titulo']}. {f['texto'][:max_chars]}" for f in fuentes)


def evaluar(e: Estado) -> Estado:
    r = json.loads(juez.invoke(EVALUAR.format(pregunta=e["pregunta"], hechas="; ".join(e["hechas"]),
                                              fuentes=formatear(e["fuentes"]))).content)
    nuevas = [s for s in r.get("nuevas", []) if isinstance(s, str) and s not in e["hechas"]][:2]
    suficiente = bool(r.get("suficiente")) or not nuevas
    linea = "EVALUAR · suficiente" if suficiente else f"EVALUAR · falta: {r.get('falta', '')} -> {nuevas}"
    return {"pendientes": [] if suficiente else nuevas, "llamadas_llm": e["llamadas_llm"] + 1,
            "rastro": e["rastro"] + [linea]}


def seguir_o_sintetizar(e: Estado) -> str:
    """La arista condicional que hace el bucle: si falta info (y quedan vueltas), otra ronda de busqueda."""
    if e["pendientes"] and e["vueltas"] < MAX_VUELTAS:
        return "buscar"
    return "sintetizar"


# ---------------------------------------------------------------- 4 · sintetizar con citas
SINTETIZAR = """Eres un investigador. Redacta un informe breve en espanol que responda la PREGUNTA usando SOLO las FUENTES.
Reglas:
1. Cada dato va seguido de su fuente entre corchetes, con el numero de la fuente: [1], [3].
2. Si dos fuentes dan cifras distintas para lo mismo, escribe "Las fuentes no coinciden:" y cita las dos.
3. Termina con una seccion "Lo que no he podido confirmar": SOLO lo que las fuentes no aclaran (sin citas).
4. No uses conocimientos propios: si no esta en las fuentes, no lo escribas.
Formato: un titulo, 3-5 puntos con los datos clave y la seccion final. Nada mas: ni notas ni explicaciones
sobre el formato. Hoy es {hoy}.

PREGUNTA: {pregunta}
FUENTES:
{fuentes}"""


def sintetizar(e: Estado) -> Estado:
    if not e["fuentes"]:
        return {"informe": "No he encontrado fuentes en la web para esta pregunta.",
                "rastro": e["rastro"] + ["SINTETIZAR · sin fuentes: no se llama al LLM"]}
    texto = llm.invoke(SINTETIZAR.format(pregunta=e["pregunta"], hoy=hoy(),
                                         fuentes=formatear(e["fuentes"], 500))).content.strip()
    # La lista de fuentes la escribe el CODIGO, no el LLM: asi ninguna URL puede ser inventada
    citadas = sorted({int(n) for n in re.findall(r"\[(\d+)\]", texto)})
    validas = {f["id"]: f for f in e["fuentes"]}
    fantasma = [n for n in citadas if n not in validas]
    lista = "\n".join(f"[{n}] {validas[n]['titulo']} · {validas[n]['url']}" for n in citadas if n in validas)
    informe = f"{texto}\n\nFUENTES\n{lista}"
    rastro = [f"SINTETIZAR · cita {len(citadas) - len(fantasma)} de {len(e['fuentes'])} fuentes"]
    if fantasma:
        rastro.append(f"   ! cita fuentes que no existen: {fantasma}")
    return {"informe": informe, "llamadas_llm": e["llamadas_llm"] + 1, "rastro": e["rastro"] + rastro}


def construir():
    g = StateGraph(Estado)
    g.add_node("planificar", planificar)
    g.add_node("buscar", buscar)
    g.add_node("evaluar", evaluar)
    g.add_node("sintetizar", sintetizar)
    g.add_edge(START, "planificar")
    g.add_edge("planificar", "buscar")
    g.add_edge("buscar", "evaluar")
    g.add_conditional_edges("evaluar", seguir_o_sintetizar, {"buscar": "buscar", "sintetizar": "sintetizar"})
    g.add_edge("sintetizar", END)
    return g.compile()


def investigar(pregunta: str) -> dict:
    t0 = time.time()
    r = construir().invoke({"pregunta": pregunta})
    return {**r, "segundos": round(time.time() - t0)}
