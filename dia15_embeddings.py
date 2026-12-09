import os
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🔢 Día 15: Embeddings")
print("=" * 70)

# ============================================
# 1. Generar embeddings con Gemini
# ============================================
textos = [
    "El gato duerme en el sofá",
    "Un felino descansa en el mueble",
    "El perro ladra en el jardín",
    "Python es un lenguaje de programación",
    "Me gusta programar en Python para IA"
]

print("\n📝 Generando embeddings con gemini-embedding-001...\n")

# ✅ CORREGIDO: Usar gemini-embedding-001 y pasar lista de strings
resultado = client.models.embed_content(
    model="gemini-embedding-001",
    contents=textos,  # Lista de strings → devuelve un embedding por cada uno
    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
)

# Extraer los valores de cada embedding
embeddings = [emb.values for emb in resultado.embeddings]

for i, texto in enumerate(textos):
    print(f"  ✅ '{texto}'")
    print(f"     Dimensión: {len(embeddings[i])} números")
    print(f"     Primeros 5 valores: {embeddings[i][:5]}\n")

# ============================================
# 2. Calcular similitud coseno entre todos
# ============================================
def similitud_coseno(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

print("=" * 70)
print("📊 Matriz de similitud coseno:\n")

print(f"{'Texto':<40} {'vs':<5} {'Texto':<40} {'Similitud':<10}")
print("-" * 95)

for i in range(len(textos)):
    for j in range(i+1, len(textos)):
        sim = similitud_coseno(embeddings[i], embeddings[j])
        print(f"{textos[i]:<40} vs {textos[j]:<40} {sim:.4f}")

# ============================================
# 3. Búsqueda semántica simple
# ============================================
print("\n" + "=" * 70)
print("🔍 Búsqueda semántica: 'animal doméstico que ronronea'\n")

query = "animal doméstico que ronronea"

# Generar embedding del query
query_result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
)
query_embedding = query_result.embeddings[0].values

# Calcular similitud con cada texto
resultados = []
for i, texto in enumerate(textos):
    sim = similitud_coseno(query_embedding, embeddings[i])
    resultados.append((texto, sim))

# Ordenar por similitud (mayor a menor)
resultados.sort(key=lambda x: -x[1])

print("Ranking de resultados:\n")
for rank, (texto, sim) in enumerate(resultados, 1):
    barra = "█" * int(sim * 40)
    print(f"  {rank}. [{sim:.4f}] {texto}")
    print(f"     {barra}")

print("\n" + "=" * 70)
print("💡 Observa:")
print("  - 'gato' y 'felino' tienen alta similitud aunque no comparten palabras")
print("  - 'Python' y 'programar' están cerca semánticamente")
print("  - Esto es la base de la búsqueda semántica y RAG")
print("\n✅ ¡Día 15 completido!")