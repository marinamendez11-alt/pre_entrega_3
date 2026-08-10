"""
rag_chain.py
------------
Capa de Recuperación + Generación Grounded: dada una pregunta del
usuario, busca los fragmentos más relevantes en ChromaDB y genera una
respuesta LCEL que SOLO puede basarse en esos fragmentos. Si la
respuesta no está en el contexto, el modelo debe decir que no la tiene.
"""

import logging
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ingest import build_or_load_vectorstore
from schemas import RespuestaRAG

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag_chain")

# top_k entre 3 y 5 fragmentos: evita el "Contexto Infinito" (pasar
# demasiados chunks degrada la atención del modelo y puede exceder
# límites de tokens).
TOP_K = 4

# --- Setup: base vectorial + modelo de embeddings (mismo modelo para
#     indexar y para consultar, evitando el error #1 de embeddings
#     no coincidentes) ---
_client, _collection, _embeddings = build_or_load_vectorstore()


def _construir_modelo() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


_modelo = _construir_modelo()
_modelo_estructurado = _modelo.with_structured_output(RespuestaRAG)

# --- Prompt de sistema: el "filtro de veracidad" ---
_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Eres un asistente técnico de RRHH. Respondé SOLO basándote en el "
        "CONTEXTO proporcionado a continuación. Si la respuesta no está en "
        "el contexto, decí explícitamente que no tenés acceso a esa "
        "información y marcá encontrado_en_contexto como false. Nunca "
        "inventes datos que no estén en el contexto. Incluí en 'referencias' "
        "los fragmentos y fuentes que efectivamente usaste para responder.",
    ),
    (
        "human",
        "CONTEXTO:\n{contexto}\n\nPREGUNTA: {pregunta}",
    ),
])

_chain = (_prompt | _modelo_estructurado).with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True,
)


def _recuperar_fragmentos(pregunta: str, top_k: int = TOP_K) -> list[dict]:
    """Convierte la pregunta en embedding y busca los top_k fragmentos
    más similares en ChromaDB (query(), no get() -- búsqueda semántica)."""
    vector_pregunta = _embeddings.embed_query(pregunta)
    resultados = _collection.query(query_embeddings=[vector_pregunta], n_results=top_k)

    fragmentos = []
    documentos = resultados.get("documents", [[]])[0]
    metadatas = resultados.get("metadatas", [[]])[0]
    for doc, meta in zip(documentos, metadatas):
        fragmentos.append({"texto": doc, "fuente": meta.get("source", "desconocida")})
    return fragmentos


async def get_rag_response(query: str) -> RespuestaRAG:
    """Punto de entrada asíncrono: recibe una pregunta, recupera contexto
    relevante de ChromaDB, y genera una respuesta grounded en ese contexto."""
    logger.info("Consulta recibida: %s", query)

    fragmentos = _recuperar_fragmentos(query)
    logger.info("Se recuperaron %d fragmentos (top_k=%d)", len(fragmentos), TOP_K)

    if not fragmentos:
        logger.info("No se encontraron fragmentos relevantes en la base vectorial.")

    contexto = "\n\n---\n\n".join(
        f"[Fuente: {f['fuente']}]\n{f['texto']}" for f in fragmentos
    )

    try:
        resultado = await _chain.ainvoke({"contexto": contexto, "pregunta": query})
        logger.info(
            "Respuesta generada (encontrado_en_contexto=%s, %d referencias)",
            resultado.encontrado_en_contexto,
            len(resultado.referencias),
        )
        return resultado
    except Exception as e:
        logger.error("Fallo la generación de la respuesta RAG: %s", str(e))
        raise
