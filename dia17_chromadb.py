import chromadb
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🗄️  Día 17: Base de Datos Vectorial con ChromaDB")
print("=" * 70)

# ============================================
# 1. Crear base de datos en memoria
# ============================================
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="documentos_ia")

print("\n📚 Base de datos creada: 'documentos_ia'\n")

# ============================================
# 2. Documentos de ejemplo
# ============================================
documentos = [
    "Python es un lenguaje de programación interpretado y de alto nivel",
    "Los transformers son la arquitectura detrás de GPT y BERT",
    "El machine learning permite a las máquinas aprender de datos",
    "Las redes neuronales están inspiradas en el cerebro humano",
    "RAG combina retrieval y generation para respuestas precisas",
    "Los embeddings convierten texto en vectores numéricos",
    "La similitud coseno mide qué tan parecidos son dos vectores",
    "Fine-tuning ajusta un modelo pre-entrenado con datos específicos",
    "Los agentes de IA pueden usar herramientas y tomar decisiones",
    "El prompt engineering es el arte de escribir buenas instrucciones"
]

# IDs únicos para cada documento
ids = [f"doc_{i}" for i in range(len(documentos))]

print(f"📝 Insertando {len(documentos)} documentos...\n")

# ============================================
# 3. ✅ CORREGIDO: Generar embeddings en batch
# ============================================
print("🧠 Generando embeddings con gemini-embedding-001...\n")

# ✅ Generar TODOS los embeddings de una vez (más rápido)
resultado = client_ia.models.embed_content(
    model="gemini-embedding-001",
    contents=documentos,  # Lista de strings
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
)

# Extraer los valores de cada embedding
embeddings = [emb.values for emb in resultado.embeddings]

print(f"✅ {len(embeddings)} embeddings generados")
print(f"   Dimensión de cada embedding: {len(embeddings[0])}\n")

# ============================================
# 4. Insertar en ChromaDB
# ============================================
collection.add(
    embeddings=embeddings,
    documents=documentos,
    ids=ids
)

print(f"✅ {len(documentos)} documentos insertados en ChromaDB\n")

# ============================================
# 5. Búsqueda semántica
# ============================================
print("=" * 70)
print("🔍 Búsqueda semántica en la base de datos\n")

queries = [
    "¿Qué es la inteligencia artificial?",
    "¿Cómo funcionan los modelos de lenguaje?",
    "¿Qué técnicas hay para mejorar respuestas de IA?"
]

for query in queries:
    print(f"\n❓ Query: '{query}'")
    print("-" * 70)
    
    # ✅ Generar embedding del query (como RETRIEVAL_QUERY)
    query_result = client_ia.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_embedding = query_result.embeddings[0].values
    
    # Buscar los 3 más similares
    resultados = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    for i, (doc, distancia) in enumerate(zip(resultados['documents'][0], resultados['distances'][0]), 1):
        # ChromaDB devuelve distancia (menor = más similar)
        similitud = 1 - distancia
        print(f"  {i}. [similitud: {similitud:.4f}] {doc}")

print("\n" + "=" * 70)
print("💡 Observa:")
print("  - La búsqueda es por SIGNIFICADO, no por palabras clave")
print("  - 'inteligencia artificial' encuentra 'machine learning' y 'redes neuronales'")
print("  - Esto es la base de RAG (que veremos en el Día 18)")

print("\n✅ ¡Día 17 completido!")