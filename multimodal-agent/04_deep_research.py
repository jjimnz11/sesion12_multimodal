"""Paso 4 · Deep research: un grafo que planifica, busca cada subpregunta en la web, evalua si le falta
informacion (y vuelve a buscar) y sintetiza un informe con citas.

    python 04_deep_research.py                        la pregunta de ejemplo
    python 04_deep_research.py "tu pregunta"          investigar otra cosa
"""
import sys

from research import construir, investigar

PREGUNTA = " ".join(sys.argv[1:]) or ("¿Qué obliga la ley en España sobre el registro de jornada en 2026, "
                                      "cómo afecta al teletrabajo y qué multas hay si no se cumple?")
print(f"PREGUNTA: {PREGUNTA}\n")
r = investigar(PREGUNTA)

print("RASTRO DEL GRAFO")
for linea in r["rastro"]:
    print(f"  {linea}")
print(f"\n{r['vueltas']} vueltas de busqueda · {len(r['fuentes'])} fuentes · "
      f"{r['llamadas_llm']} llamadas al LLM · {r['segundos']} s\n")
print("INFORME\n" + r["informe"])

construir().get_graph().draw_mermaid_png(output_file_path="grafo_research.png", max_retries=5)
print("\nDiagrama del grafo guardado en grafo_research.png")
