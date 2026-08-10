"""
ingest.py
---------
Módulo de Ingesta (Setup): lee los documentos de /data, los fragmenta
(chunking) con RecursiveCharacterTextSplitter, y los persiste como
embeddings en una colección local de ChromaDB.

Se puede correr como script (python ingest.py) para poblar la base una
sola vez, o importar build_or_load_vectorstore() desde rag_chain.py.
"""

import logging
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")

DATA_DIR = Path(__file__).parent / "data"
VECTORSTORE_DIR = Path(__file__).parent / "vectorstore"
COLLECTION_NAME = "politicas_empresa"

# Chunking: mínimo 500 tokens con 50 de overlap, medido en caracteres como
# aproximación práctica (RecursiveCharacterTextSplitter mide caracteres,
# no tokens exactos; para validar tokens reales se usaría tiktoken).
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def cargar_documentos(data_dir: Path) -> list[dict]:
    """Lee todos los .txt y .md de la carpeta de datos."""
    documentos = []
    for path in sorted(data_dir.glob("*")):
        if path.suffix.lower() in (".txt", ".md"):
            texto = path.read_text(encoding="utf-8")
            documentos.append({"texto": texto, "fuente": path.name})
    logger.info("Se cargaron %d documentos de %s", len(documentos), data_dir)
    return documentos


def fragmentar_documentos(documentos: list[dict]) -> tuple[list[str], list[dict], list[str]]:
    """Aplica RecursiveCharacterTextSplitter respetando la jerarquía de
    separadores (párrafos > líneas > espacios > caracteres)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    textos, metadatas, ids = [], [], []
    for doc in documentos:
        chunks = splitter.split_text(doc["texto"])
        for i, chunk in enumerate(chunks):
            textos.append(chunk)
            metadatas.append({"source": doc["fuente"], "chunk_index": i})
            # IDs deterministas (no aleatorios): hash del nombre de archivo +
            # índice de chunk, para que un upsert reemplace el mismo chunk
            # si el documento se reprocesa, en vez de duplicarlo.
            ids.append(f"{doc['fuente']}::chunk_{i}")

    logger.info("Se generaron %d chunks a partir de %d documentos", len(textos), len(documentos))
    return textos, metadatas, ids


def build_or_load_vectorstore():
    """Inicializa (o reutiliza) la colección persistente de ChromaDB.
    Si la colección ya tiene documentos, NO vuelve a indexar todo desde
    cero — evita gasto innecesario de tiempo y de llamadas a la API de
    embeddings."""
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() > 0:
        logger.info(
            "La colección '%s' ya tiene %d chunks indexados. Se omite la reingesta.",
            COLLECTION_NAME,
            collection.count(),
        )
        return client, collection, embeddings

    logger.info("La colección está vacía. Iniciando ingesta completa...")
    documentos = cargar_documentos(DATA_DIR)
    textos, metadatas, ids = fragmentar_documentos(documentos)

    # Se generan los embeddings en batch (una sola llamada a la API,
    # no una por chunk) y se guardan con upsert: si un ID ya existe,
    # actualiza; si no, lo crea.
    vectores = embeddings.embed_documents(textos)
    collection.upsert(
        ids=ids,
        embeddings=vectores,
        documents=textos,
        metadatas=metadatas,
    )
    logger.info("Ingesta completa: %d chunks persistidos en %s", len(textos), VECTORSTORE_DIR)

    return client, collection, embeddings


if __name__ == "__main__":
    build_or_load_vectorstore()
