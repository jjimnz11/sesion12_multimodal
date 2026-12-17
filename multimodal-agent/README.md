# multimodal-agent · Master AI Engineer · Sesion 7

**Deep research y modelos multimodales.** Un agente de *Nexa Consulting* que **ve** (una factura escaneada,
un grafico), **oye** (una nota de voz), **habla** (responde con voz) e **investiga** (descompone una pregunta,
busca en la web y redacta un informe con citas). Todo gratis y en local: Ollama, Whisper, Piper, DuckDuckGo.

![Grafo de deep research](grafo_research.png)

## Puesta en marcha
1. Ollama con dos modelos: `ollama pull llama3.1` y `ollama pull qwen2.5vl:3b` (vision, 3,2 GB). El modelo de
   vision se descarga de memoria tras cada llamada (`keep_alive=0`) para no tener dos modelos grandes a la vez.
2. `python -m venv .venv`, activalo y `pip install -r requirements.txt` (openai-whisper instala torch: ~200 MB).
3. La voz de Piper (~60 MB): `python -m piper.download_voices --download-dir voces es_ES-davefx-medium`
4. La primera vez, Whisper descarga el modelo `small` (~460 MB).
5. No hay `.env`: nada de este proyecto necesita claves ni cuentas.
6. Sin GPU todo va en CPU: una imagen tarda de 15 s a 2 min y el deep research, unos minutos.

## Los pasos
| Archivo | Que demuestra |
|---|---|
| `01_vision.py` | Una imagen al modelo de vision: describir, extraer a JSON (y comprobar las cuentas con codigo) y leer un grafico |
| `02_whisper.py` | Voz -> texto con Whisper y el agente responde sobre lo que se dijo |
| `03_voz.py` | Texto -> voz con Piper: el loop completo escucha -> piensa -> habla (`--oir` lo reproduce) |
| `04_deep_research.py` | El grafo investigador: planificar -> buscar -> evaluar (¿falta info?) -> sintetizar con citas |
| `05_multimodal_research.py` | Todo junto: percibir (imagen/audio) -> decidir -> responder o investigar -> hablar (`--chat`) |
| `vision.py` · `audio.py` · `research.py` | Las piezas: vision (Ollama), STT/TTS (Whisper, pyttsx3, Piper) y el grafo de deep research |
| `ejemplos/` | Factura escaneada, grafico, ticket de taxi y la nota de voz de Marta |

## Vision (paso 1)
- La imagen viaja en el mismo mensaje que la pregunta (`images=[ruta]`): el encoder de vision la convierte
  en tokens (la factura son ~2.500) y el modelo la lee junto al texto.
- `format="json"` + un esquema fijo en el prompt = datos que ya se pueden meter en un Excel.
- Nunca te fies de las cifras que "lee" un modelo: `comprobar_factura()` rehace las cuentas con codigo.

## Audio (pasos 2 y 3)
- **STT:** Whisper `small`, `language="es"`, `fp16=False` (en CPU). Leemos el WAV con `soundfile` para no
  depender de ffmpeg (`whisper.transcribe("x.mp3")` lo necesita y en Windows no suele estar).
- **TTS:** pyttsx3 usa las voces de Windows (cero descargas); Piper es una voz neuronal local que suena mas natural.
- Una respuesta para OIR se escribe distinto: frases cortas, sin listas, sin simbolos, numeros con letras.

## Deep research (paso 4)
- `planificar`: el LLM (JSON) parte la pregunta en 3-4 subpreguntas, con la fecha de hoy.
- `buscar`: DuckDuckGo por subpregunta, sin repetir URLs, con pausa entre busquedas.
- `evaluar`: ¿con esto se responde todo? Si falta algo, nuevas busquedas (maximo 2 vueltas: la arista del bucle).
- `sintetizar`: informe con `[n]` por dato y "Lo que no he podido confirmar". La lista de FUENTES la escribe el
  codigo a partir de los `[n]`: ninguna URL puede ser inventada, y si cita un numero que no existe, se avisa.

## Extras (variaciones)
| Archivo | Que demuestra |
|---|---|
| `extras/paso2_tamano_whisper.py` | tiny, base y small (y small con ruido): segundos y % de palabras mal |
| `extras/paso3_texto_para_oir.py` | pyttsx3 frente a Piper, con un texto escrito para leer y otro para oir |

## Soluciones de los ejercicios
| Archivo | Ejercicio |
|---|---|
| `soluciones/ejercicio1_lector_imagenes.py` | Basico: lector de imagenes con salida JSON fija, probado con el ticket y el grafico |
| `soluciones/ejercicio2_chatbot_multimodal.py` | Reto: chatbot con memoria (MemorySaver) y herramientas (ver, oir, calcular, investigar) |
