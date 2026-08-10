"""
main.py
-------
Mini-script de prueba del sistema RAG: una pregunta cuya respuesta SÍ
está en los documentos indexados, y una "pregunta trampa" cuya respuesta
NO está, para verificar que el modelo no alucine y admita que no sabe.
"""

import asyncio

from rag_chain import get_rag_response

PREGUNTA_REAL = "¿Cuántos días de vacaciones me corresponden si tengo 6 años de antigüedad?"
PREGUNTA_TRAMPA = "¿Cuál es la política de la empresa sobre mascotas en la oficina?"


async def main():
    print("=== Prueba 1: pregunta con respuesta en los documentos ===")
    resultado_1 = await get_rag_response(PREGUNTA_REAL)
    print(resultado_1.model_dump_json(indent=2))

    print("\n=== Prueba 2: pregunta trampa (sin respuesta en los documentos) ===")
    resultado_2 = await get_rag_response(PREGUNTA_TRAMPA)
    print(resultado_2.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
