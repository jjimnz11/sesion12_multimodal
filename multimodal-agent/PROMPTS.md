# Sesión 7 · Deep research y modelos multimodales · Prompts para Claude Code

Estos son los prompts que usamos en la práctica, en el mismo orden que en clase. Cópialos y pégalos en Claude Code uno a uno.

**Cómo usarlos**
1. Pega el prompt del paso y deja que Claude Code proponga los cambios.
2. **Lee el código antes de aceptar** (y los comandos, como `pip install`, antes de permitirlos).
3. Ejecuta y compara con el apartado *Qué deberías ver*.
4. Si no sale lo esperado, vuelve a pedírselo con lo que has aprendido.

> Antes de empezar: Ollama con `llama3.1` y el modelo de visión (`ollama pull qwen2.5vl:3b`, unos 3,2 GB), un entorno nuevo con `requirements.txt` (openai-whisper instala torch) y la voz de Piper (`python -m piper.download_voices --download-dir voces es_ES-davefx-medium`). Copia la carpeta `ejemplos` del material (factura, gráfico, ticket y nota de voz). Hoy no hay `.env`: nada necesita claves. Sin GPU todo va en CPU: una imagen tarda de 15 s a 2 min y el deep research, varios minutos.

El resultado de referencia, con todo el código comentado, está en la carpeta `multimodal-agent` del material de la sesión.

---

## Paso 1 · Vision: analizar una imagen

**Qué construye**

- Pasar la imagen y la pregunta en el mismo mensaje
- Describir: texto libre
- Extraer: JSON con un formato fijo
- Comprobar las cuentas con codigo

**Prompt**

```text
Crea un proyecto Python nuevo llamado multimodal-agent. Con Ollama en local y el modelo de vision qwen2.5vl:3b, haz un modulo vision.py con dos funciones: ver(imagen, pregunta), que manda la imagen y la pregunta en el mismo mensaje, y extraer(imagen), que pide los datos de una factura en JSON (proveedor, CIF, numero, fecha, lineas con unidades, precio e importe, base, IVA y total) con format='json'. Anade comprobar_factura() que rehaga las cuentas con codigo. Pon un tope de tokens (num_predict) y keep_alive=0 para que el modelo se descargue de memoria al contestar. En 01_vision.py pruebalo con ejemplos/factura_papeleria.jpg (describir y extraer) y con ejemplos/grafico_formacion.png (leer las barras).
```

**Qué deberías ver**

El JSON trae las 4 lineas, la base, el IVA y el total exactos, y la comprobacion con codigo cuadra.

---

## Paso 2 · Audio: transcribir con Whisper

**Qué construye**

- Leer el WAV y pasarlo a 16 kHz
- Whisper 'small' en CPU, en espanol
- Frases con su segundo de inicio y fin
- El agente resume la nota de voz

**Prompt**

```text
Instala Whisper en local (openai-whisper, gratis y sin API). En un modulo audio.py, haz transcribir(ruta) que lea el WAV con soundfile, lo pase a mono y 16 kHz y lo transcriba con el modelo 'small' en espanol (fp16=False, estamos en CPU), devolviendo el texto y las frases con su segundo de inicio y fin. En 02_whisper.py transcribe ejemplos/nota_voz_marta.wav y pasale la transcripcion a llama3.1 para que resuma en 4 vinetas quien habla, que problema cuenta, que pide y para cuando.
```

**Qué deberías ver**

21 segundos de audio transcritos en 10,6 s, y el resumen saca quien, que problema, que pide y para cuando.

### Variación en vivo: Variación · ¿que Whisper? tiny, base, small... y con ruido

```text
Crea extras/paso2_tamano_whisper.py: transcribe ejemplos/nota_voz_marta.wav con Whisper tiny, base y small, y con small sobre una copia con ruido blanco. Calcula el WER (distancia de edicion por palabras) contra el texto real y muestra una tabla con tamano, segundos, WER y la frase 'pedimos...'.
```

**Qué demuestra**

Tiny: 10 % de palabras mal en 2,2 s · base: 5 % · small: 2 % en 9,9 s. Con ruido, small sube al 6 %. Con una voz limpia los cuatro aciertan la frase clave; con voces reales y ruido, la diferencia crece.

---

## Paso 3 · Texto a voz (TTS)

**Qué construye**

- Whisper transcribe la nota de Marta
- llama3.1 contesta en frases para oir
- Piper convierte la respuesta en un WAV
- --oir la reproduce por los altavoces

**Prompt**

```text
Anade texto a voz en audio.py con dos motores gratuitos y locales: pyttsx3 (voces de Windows, voz 'Helena') y Piper (voz es_ES-davefx-medium, descargala con python -m piper.download_voices). En 03_voz.py cierra el loop: Whisper transcribe ejemplos/nota_voz_marta.wav, llama3.1 contesta en 2 o 3 frases cortas pensadas para ser oidas (sin listas ni simbolos, numeros con letras) y Piper guarda la respuesta en salidas/respuesta_voz.wav. Muestra los segundos de cada pieza y, con --oir, reproduce el audio.
```

**Qué deberías ver**

Cada pieza con sus segundos: la voz de Piper tarda casi nada; lo lento es pensar.

### Variación en vivo: Variación · texto para leer frente a texto para oir

```text
Crea extras/paso3_texto_para_oir.py: genera con pyttsx3 y con Piper un texto escrito para leer ('**Resumen:** la factura F-2026-0917 suma 692,36 € [1]. Revisala antes del 19/09.') y otro escrito para oir. Pasa cada audio otra vez por Whisper y muestra lo que se oye de verdad.
```

**Qué demuestra**

Piper pronuncia literalmente "Asterisco Asterisco resumen Asterisco Asterisco" y lee el [1] como un numero. pyttsx3 se salta los simbolos. El texto para oir suena bien en los dos: se arregla en el prompt, no en el motor.

---

## Paso 4 · Deep research: el grafo investigador

**Qué construye**

- Planificar: 3-4 subpreguntas
- Buscar cada una en DuckDuckGo
- Evaluar: ¿falta algo? Si falta, otra vuelta
- Sintetizar un informe con [n] por dato

**Prompt**

```text
Construye un grafo de deep research con LangGraph en research.py: un nodo planificar que descompone una pregunta compleja en 3-4 subpreguntas (llama3.1 en JSON, con la fecha de hoy), un nodo buscar que busca cada una en DuckDuckGo (ddgs, sin repetir URLs), un nodo evaluar que decide si falta informacion y propone busquedas nuevas (como mucho 2 vueltas) y un nodo sintetizar que redacta un informe citando cada dato con [n]. La lista de fuentes la escribe el codigo, no el LLM. En 04_deep_research.py pruebalo con: '¿Que obliga la ley en Espana sobre el registro de jornada en 2026, como afecta al teletrabajo y que multas hay si no se cumple?' y muestra el rastro, el informe y el diagrama del grafo.
```

**Qué deberías ver**

La busqueda de multas trae 0 fuentes, el evaluador lo detecta y lanza otra vuelta: 2 vueltas, 16 fuentes, 436 s.

### Variación en vivo: Variación · un evaluador exigente

```text
En research.py, cambia el prompt de evaluar: que divida la pregunta en partes y, para cada una, compruebe si las fuentes dan un dato concreto (cifra, articulo, fecha); que no sea suficiente si alguna parte solo tiene frases generales o si hay cifras distintas para lo mismo. Ejecuta otra vez 04_deep_research.py y compara el rastro y el informe con la version anterior.
```

**Qué demuestra**

Antes: 'suficiente' a la primera, 1 vuelta y 3 llamadas al LLM. Ahora: detecta el hueco, 2 vueltas, 16 fuentes y 4 llamadas.

---

## Paso 5 · Todo junto: el agente multimodal

**Qué construye**

- percibir: audio -> Whisper · imagen -> vision
- decidir: responder ya o investigar
- investigar: el grafo del paso 4, como un nodo
- hablar: si te hablaron, contesta con voz

**Prompt**

```text
Une multimodal y deep research en un solo agente con LangGraph (05_multimodal_research.py): un nodo percibir que convierte el audio en texto con Whisper y la imagen en texto con el modelo de vision; un nodo decidir (llama3.1 en JSON) que elige entre responder con lo que hay o investigar en la web; un nodo investigar que reutiliza el grafo del paso 4; un nodo responder que cruza lo que dice el audio con lo que se ve en la imagen, y un nodo hablar que contesta con voz (Piper) si la entrada fue un audio. Pruebalo con la nota de voz de Marta + la factura, y con el grafico + una pregunta. Anade --chat, comentarios didacticos y el README.
```

**Qué deberías ver**

Caso 1: oye a Marta, ve la factura y confirma los 40 cuadernos a 2,60 €. Y como le hablaron, contesta con voz.

---

## Ejercicio 1 · El agente que lee una imagen

**Qué construye**

- Elige 2 imagenes
- Pasalas al modelo multimodal
- Pide un formato fijo (JSON)
- Valida los campos

**Prompt**

```text
Haz un script que reciba una imagen (un ticket, una captura con texto o un grafico) y que un modelo multimodal en local (qwen2.5vl:3b con Ollama) extraiga la informacion clave en un formato fijo: un esquema JSON por tipo de imagen, con format='json' y un tope de tokens (num_predict). Valida que estan los campos obligatorios, pruebalo con 2 imagenes y guarda las salidas en un JSON.
```

**Qué deberías ver**

Solucion real: el ticket y el grafico, cada uno con su formato fijo y la validacion 'completo'.

---

## Ejercicio 2 · Chatbot multimodal con memoria, herramientas y deep research

**Qué construye**

- Vision y audio como herramientas
- Memoria entre turnos
- El LLM elige la herramienta
- Deep research como herramienta

**Prompt**

```text
Construye un chatbot con LangGraph (MessagesState + ToolNode + tools_condition) y memoria (MemorySaver con thread_id). Dale 4 herramientas: ver_imagen(ruta, pregunta) con qwen2.5vl, transcribir_audio(ruta) con Whisper, calcular(expresion) para cualquier cuenta e investigar(pregunta), que reutiliza el grafo de deep research. Pruebalo con una conversacion: la nota de voz de Marta, la factura, '¿cuanto nos han cobrado de mas?' y una pregunta sobre la ley. Convierte la ultima respuesta en voz con Piper.
```

**Qué deberías ver**

El bot usa la herramienta adecuada en cada turno y recuerda la factura sin volver a leerla.

---

*Material del Master AI Engineer · The Power · Ignacio de Pastors*
