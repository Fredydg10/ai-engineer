import time
import os

from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="Mi RAG API", version="1.0")

# ============================================
# 1. Cargar el RAG al iniciar
# ============================================
print("🚀 Iniciando API con RAG...")

with open("mis_apuntes.txt", "r", encoding="utf-8") as f:
    texto = f.read()

chunks = [c.strip() for c in texto.split("\n\n") if len(c.strip()) > 20]

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="mis_apuntes")

if collection.count() == 0:
    resultado = client_ia.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    embeddings = [emb.values for emb in resultado.embeddings]
    collection.add(
        embeddings=embeddings,
        documents=chunks,
        ids=[f"b_{i}" for i in range(len(chunks))]
    )

print(f"✅ RAG listo ({collection.count()} bloques)")

# ============================================
# 2. Modelo de request/response
# ============================================
class PreguntaRequest(BaseModel):
    pregunta: str
    max_resultados: int = 3

class RespuestaResponse(BaseModel):
    respuesta: str
    contexto_usado: list[str]
    tiempo_segundos: float

# ============================================
# 3. Endpoint principal
# ============================================
@app.post("/preguntar", response_model=RespuestaResponse)
def preguntar(request: PreguntaRequest):
    """Responde preguntas basándose en los apuntes"""
    inicio = time.time()
    
    # Retrieval
    resp_query = client_ia.models.embed_content(
        model="gemini-embedding-001",
        contents=request.pregunta,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_emb = resp_query.embeddings[0].values
    
    resultados = collection.query(
        query_embeddings=[query_emb],
        n_results=request.max_resultados
    )
    
    contexto = "\n\n---\n\n".join(resultados['documents'][0])
    
    # Generation
    prompt = f"""Responde basándote SOLO en este contexto. Si no está, di "No tengo esa información".

Contexto:
{contexto}

Pregunta: {request.pregunta}

Respuesta:"""
    
    respuesta = client_ia.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3, max_output_tokens=400)
    )
    
    tiempo = time.time() - inicio
    
    return RespuestaResponse(
        respuesta=respuesta.text,
        contexto_usado=resultados['documents'][0],
        tiempo_segundos=round(tiempo, 2)
    )

# ============================================
# 4. Endpoint de salud
# ============================================
@app.get("/health")
async def health():
    return {"status": "ok", "bloques": collection.count()}

# ============================================
# 5. Ejecutar
# ============================================
if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 70)
    print("🌐 API corriendo en: http://localhost:8000")
    print("📚 Documentación Swagger: http://localhost:8000/docs")
    print("=" * 70)
    uvicorn.run(app, host="0.0.0.0", port=8000)