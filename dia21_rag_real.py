import chromadb
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("📚 Día 21: RAG Real - Pregúntale a tus propios apuntes")
print("=" * 70)

# ============================================
# 1. Cargar documento real
# ============================================
archivo = "mis_apuntes.txt"

if not os.path.exists(archivo):
    print(f"❌ No encuentro {archivo}")
    print("   Crea el archivo con tus apuntes reales")
    exit()

with open(archivo, "r", encoding="utf-8") as f:
    texto_completo = f.read()

print(f"📄 Archivo cargado: {archivo}")
print(f"   Caracteres: {len(texto_completo)}")
print(f"   Líneas: {len(texto_completo.splitlines())}\n")

# ============================================
# 2. Chunking inteligente por secciones
# ============================================
def chunk_por_secciones(texto: str) -> list[str]:
    """
    Divide el texto por bloques separados por líneas en blanco.
    Más inteligente que chunk por palabras fijas.
    """
    bloques = texto.split("\n\n")
    # Filtrar bloques muy pequeños (menos de 20 caracteres)
    chunks = [b.strip() for b in bloques if len(b.strip()) > 20]
    return chunks

chunks = chunk_por_secciones(texto_completo)
print(f"✂️  Chunking por secciones: {len(chunks)} bloques\n")

for i, chunk in enumerate(chunks[:5], 1):
    preview = chunk.replace("\n", " ")[:80]
    print(f"  Bloque {i}: {preview}...")
print("  ...\n")

# ============================================
# 3. Indexar en Chroma
# ============================================
print("🧠 Generando embeddings...\n")

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="mis_apuntes")

resultado = client_ia.models.embed_content(
    model="gemini-embedding-001",
    contents=chunks,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
)
embeddings = [emb.values for emb in resultado.embeddings]

collection.add(
    embeddings=embeddings,
    documents=chunks,
    ids=[f"bloque_{i}" for i in range(len(chunks))]
)

print(f"✅ {collection.count()} bloques indexados\n")

# ============================================
# 4. Sistema de preguntas
# ============================================
def preguntar(pregunta: str) -> str:
    """RAG completo"""
    # Retrieval
    resp_query = client_ia.models.embed_content(
        model="gemini-embedding-001",
        contents=pregunta,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_emb = resp_query.embeddings[0].values
    
    resultados = collection.query(
        query_embeddings=[query_emb],
        n_results=3
    )
    
    contexto = "\n\n---\n\n".join(resultados['documents'][0])
    
    # Mostrar qué encontró
    print(f"\n📋 Contexto recuperado ({len(resultados['documents'][0])} bloques):")
    for i, doc in enumerate(resultados['documents'][0], 1):
        print(f"   {i}. {doc[:100]}...")
    
    # Generation
    prompt = f"""Eres un asistente que responde preguntas basándote SOLO en los apuntes del estudiante.

APUNTES DEL ESTUDIANTE:
{contexto}

PREGUNTA: {pregunta}

Responde de forma clara y concisa. Si la información no está en los apuntes, dilo honestamente."""
    
    respuesta = client_ia.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=400
        )
    )
    
    return respuesta.text

# ============================================
# 5. Modo interactivo
# ============================================
print("=" * 70)
print("🤖 Modo interactivo: pregúntale a tus apuntes")
print("   Escribe 'salir' para terminar\n")

while True:
    pregunta = input("❓ Tu pregunta: ").strip()
    
    if pregunta.lower() in ['salir', 'exit']:
        print("\n👋 ¡Hasta luego!")
        break
    
    if not pregunta:
        continue
    
    print(f"\n🤖 Respondiendo...\n")
    respuesta = preguntar(pregunta)
    print(f"\n💬 Respuesta:\n{respuesta}\n")
    print("-" * 70)