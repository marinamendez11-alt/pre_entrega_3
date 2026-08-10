# Sistema de Recuperación Semántica Local (RAG)

Sistema RAG end-to-end: ingiere documentos internos (políticas de RRHH de
ejemplo), los indexa en una base vectorial local persistente (ChromaDB), y
responde preguntas basándose **exclusivamente** en esos documentos — si la
respuesta no está en el contexto recuperado, el sistema lo admite en vez de
inventar (grounded generation).

## Estructura del proyecto

```
data/                       -> Dataset de ejemplo (3 archivos .md de políticas de RRHH)
ingest.py                   -> Módulo de ingesta: chunking + persistencia en ChromaDB
schemas.py                  -> Modelo Pydantic de la respuesta (texto + referencias)
rag_chain.py                -> Recuperación (query a ChromaDB) + generación grounded (LCEL)
main.py                     -> Script de prueba: pregunta real + pregunta trampa
vectorstore/                -> Se crea automáticamente al correr ingest.py (persistencia local)
.env.example                -> Variables de entorno necesarias
requirements.txt
```

## Instalación

1. Creá y activá un entorno virtual con Python 3.12:

```bash
python -m venv venv
source venv/bin/activate   # en Windows: venv\Scripts\activate
```

2. Instalá las dependencias:

```bash
pip install -r requirements.txt
```

3. Copiá `.env.example` a `.env` y completá tu API key de OpenAI:

```bash
cp .env.example .env
```

## Cómo correrlo

### Paso 1 (opcional): poblar la base vectorial de forma explícita

```bash
python ingest.py
```

Esto lee los archivos de `/data`, los fragmenta con `RecursiveCharacterTextSplitter`
(chunks de 500 caracteres con 50 de overlap) y los persiste en `./vectorstore`.

Si la colección ya tiene datos, el script **no vuelve a indexar** — evita gasto
innecesario de tiempo y de llamadas a la API de embeddings. Para forzar una
reingesta completa, borrá la carpeta `vectorstore/` antes de correr de nuevo.

Este paso es opcional porque `rag_chain.py` también llama automáticamente a
`build_or_load_vectorstore()` la primera vez que se importa.

### Paso 2: correr las pruebas

```bash
python main.py
```

## Qué hace cada prueba

**Prueba 1 — pregunta con respuesta en los documentos:**
> "¿Cuántos días de vacaciones me corresponden si tengo 6 años de antigüedad?"

El sistema debe recuperar el fragmento de `politica_licencias.md` que menciona
los 21 días a partir del quinto año, y responder correctamente citando esa
fuente.

**Prueba 2 — pregunta trampa (sin respuesta en los documentos):**
> "¿Cuál es la política de la empresa sobre mascotas en la oficina?"

Ninguno de los documentos indexados menciona mascotas. El sistema debe
responder que no tiene esa información (`encontrado_en_contexto: false`), en
vez de inventar una política que no existe.

## Ejemplo de salida esperada

```json
{
  "respuesta": "Con 6 años de antigüedad te corresponden 21 días corridos de vacaciones, ya que ese beneficio aplica a partir del quinto año.",
  "referencias": [
    {
      "fuente": "politica_licencias.md",
      "fragmento": "A partir del quinto año de antigüedad, este período se extiende a 21 días corridos."
    }
  ],
  "encontrado_en_contexto": true
}
```

Para la pregunta trampa:

```json
{
  "respuesta": "No tengo acceso a información sobre una política de mascotas en la oficina en los documentos disponibles.",
  "referencias": [],
  "encontrado_en_contexto": false
}
```

## Decisiones de diseño y buenas prácticas aplicadas

- **Chunking con jerarquía de separadores:** `RecursiveCharacterTextSplitter`
  intenta respetar párrafos completos antes de cortar por líneas o espacios,
  minimizando que un concepto quede partido a la mitad.
- **IDs deterministas:** cada chunk se identifica como `nombre_archivo::chunk_N`,
  no con un ID aleatorio — así un `upsert` actualiza el chunk correcto si el
  documento se reprocesa, en vez de duplicarlo.
- **Mismo modelo de embeddings para indexar y consultar:** tanto `ingest.py`
  como `rag_chain.py` usan `OpenAIEmbeddings(model="text-embedding-3-small")` —
  mezclar modelos de embeddings distintos produce resultados de similitud sin
  sentido.
- **top_k acotado (4 fragmentos):** evita el problema de "Contexto Infinito"
  (pasar demasiados chunks degrada la atención del modelo y puede exceder
  límites de tokens).
- **Persistencia verificada antes de reindexar:** `build_or_load_vectorstore()`
  chequea `collection.count()` antes de volver a procesar todos los documentos.
- **Salida validada con Pydantic:** `RespuestaRAG` obliga a que la respuesta
  incluya referencias explícitas y un flag `encontrado_en_contexto`, en vez de
  devolver solo texto libre.
- **Resiliencia:** la cadena LCEL usa `.with_retry()` con backoff exponencial
  ante fallos de formato o de red.
