import chromadb
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🔧 Día 20: Pipeline RAG Completo")
print("=" * 70)

# ============================================
# ETAPA 1: CHUNKING
# ============================================
def chunk_texto(texto: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Divide texto en chunks.
    chunk_size: máximo de palabras por chunk
    overlap: palabras que se repiten entre chunks (para no perder contexto)
    """
    palabras = texto.split()
    chunks = []
    i = 0
    while i < len(palabras):
        chunk = " ".join(palabras[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap  # Avanzamos restando el overlap
    return chunks

# Documento de ejemplo (largo)
documento_largo = """
La inteligencia artificial es un campo de la computación que busca crear sistemas 
capaces de realizar tareas que normalmente requieren inteligencia humana. Estas tareas 
incluyen reconocimiento de voz, toma de decisiones, traducción de idiomas y 
reconocimiento de patrones.

El machine learning es una subdisciplina de la IA que se enfoca en desarrollar algoritmos 
que aprenden automáticamente de los datos. En lugar de programar reglas explícitas, los 
sistemas de ML identifican patrones en los datos y los usan para hacer predicciones.

Los deep learning y las redes neuronales son una rama del machine learning inspirada en 
el cerebro humano. Las redes neuronales artificiales consisten en capas de nodos 
interconectados que procesan información de forma distribuida.

Los transformers, introducidos en 2017, revolucionaron el procesamiento de lenguaje natural. 
Su mecanismo de atención permite procesar secuencias completas en paralelo, capturando 
relaciones de largo alcance entre tokens.

Los LLMs (Large Language Models) son transformers entrenados con cantidades masivas de texto. 
Modelos como GPT, Claude y Gemini son ejemplos de LLMs que pueden generar texto coherente, 
responder preguntas y realizar tareas complejas.

El fine-tuning es el proceso de adaptar un modelo pre-entrenado a tareas específicas 
usando datos especializados. Esto permite que un modelo genérico se convierta en un 
experto en un dominio particular, como medicina o derecho.

RAG (Retrieval Augmented Generation) combina un sistema de recuperación de información 
con un LLM. En lugar de confiar solo en el conocimiento del modelo, RAG busca documentos 
relevantes y los incluye en el prompt, mejorando la precisión y reduciendo alucinaciones.

Los embeddings son representaciones numéricas de datos (texto, imágenes, audio) que 
capturan su significado semántico. Los modelos de embeddings convierten cada pieza de 
contenido en un vector de alta dimensión que puede compararse con otros vectores.

La similitud coseno es una métrica que mide qué tan similares son dos vectores en el 
espacio. Va de -1 (opuestos) a 1 (idénticos), y es fundamental para buscar documentos 
relevantes en sistemas RAG.

Las bases de datos vectoriales como ChromaDB, Pinecone y Qdrant están diseñadas para 
almacenar y buscar embeddings de forma eficiente. Usan índices especiales como HNSW 
para encontrar los vectores más cercanos en milisegundos, incluso con millones de 
documentos.
"""

print("\n📄 Documento original: 10 párrafos\n")

chunks = chunk_texto(documento_largo, chunk_size=50, overlap=10)
print(f"✂️  Chunking: {len(chunks)} chunks generados\n")

for i, chunk in enumerate(chunks[:3], 1):
    print(f"  Chunk {i}: {chunk[:80]}...")
print("  ...\n")

# ============================================
# ETAPA 2: INDEXING
# ============================================
print("🧠 Generando embeddings y creando índice...\n")

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="rag_demo")

resultado = client_ia.models.embed_content(
    model="gemini-embedding-001",
    contents=chunks,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
)
embeddings = [emb.values for emb in resultado.embeddings]

collection.add(
    embeddings=embeddings,
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"✅ {collection.count()} chunks indexados\n")

# ============================================
# ETAPA 3 + 4: RETRIEVAL + GENERATION
# ============================================
def rag_pregunta(pregunta: str) -> str:
    """Pipeline completo: retrieve + generate"""
    # RETRIEVAL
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
    
    # GENERATION
    prompt = f"""Usa SOLO el siguiente contexto para responder la pregunta.
Si la respuesta no está en el contexto, di "No tengo información sobre eso".

CONTEXTO:
{contexto}

PREGUNTA: {pregunta}

RESPUESTA:"""
    
    respuesta = client_ia.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=300
        )
    )
    
    return respuesta.text, contexto

# ============================================
# PROBAR EL RAG
# ============================================
print("=" * 70)
print("🧪 Probando el sistema RAG\n")

preguntas = [
    "¿Qué es RAG?",
    "¿Cómo funcionan los embeddings?",
    "¿Qué son las bases de datos vectoriales?",
    "¿Cuál es la capital de Francia?"  # ← No debería estar
]

for pregunta in preguntas:
    print(f"\n❓ {pregunta}")
    print("-" * 70)
    respuesta, contexto = rag_pregunta(pregunta)
    print(f"🤖 {respuesta}")

print("\n" + "=" * 70)
print("✅ ¡Día 20 completido!")