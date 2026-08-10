"""
schemas.py
----------
Modelo Pydantic de la respuesta del sistema RAG: el texto de la
respuesta y las referencias (fuentes) usadas para construirla.
"""

from pydantic import BaseModel, Field


class Referencia(BaseModel):
    fuente: str = Field(description="Nombre del archivo de origen del fragmento usado.")
    fragmento: str = Field(description="Extracto breve del fragmento recuperado que sustenta la respuesta.")


class RespuestaRAG(BaseModel):
    respuesta: str = Field(
        description="Respuesta a la pregunta del usuario, basada exclusivamente en el contexto recuperado."
    )
    referencias: list[Referencia] = Field(
        default_factory=list,
        description="Lista de fragmentos y fuentes usados para construir la respuesta. Vacía si no se encontró información relevante.",
    )
    encontrado_en_contexto: bool = Field(
        description="True si la respuesta se pudo fundamentar en el contexto recuperado; False si no había información suficiente."
    )
