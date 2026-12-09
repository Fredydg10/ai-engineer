import os
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🔄 Día 16: Comparar modelos de embeddings")
print("=" * 70)

# Pares de textos (similares y diferentes)
pares_textos = [
    ("El gato maúlla", "El felino hace ruido"),           # Similar
    ("Me gusta programar", "Odio el código"),              # Opuesto
    ("Python es genial", "Java también es bueno"),         # Relacionado
    ("La pizza está rica", "El clima está nublado"),       # No relacionado
]

def similitud_coseno(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# ============================================
# MODELO 1: gemini-embedding-001 (texto puro)
# ============================================
print("\n🤖 MODELO 1: gemini-embedding-001 (3072 dimensiones)\n")

resultados_001 = []
for texto1, texto2 in pares_textos:
    # Embedding 1
    resp1 = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texto1,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
    )
    emb1 = resp1.embeddings[0].values
    
    # Embedding 2
    resp2 = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texto2,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
    )
    emb2 = resp2.embeddings[0].values
    
    sim = similitud_coseno(emb1, emb2)
    resultados_001.append((texto1, texto2, sim))
    print(f"  '{texto1}' vs '{texto2}' → {sim:.4f}")

# ============================================
# MODELO 2: gemini-embedding-2 (multimodal, 3072 dimensiones)
# ============================================
print("\n🤖 MODELO 2: gemini-embedding-2 (multimodal, 3072 dimensiones)\n")

def preparar_texto_embedding2(texto, es_query=True):
    """Prepara el texto con el formato que pide gemini-embedding-2"""
    if es_query:
        return f"task: sentence similarity | query: {texto}"
    else:
        return f"task: sentence similarity | query: {texto}"

resultados_2 = []
for texto1, texto2 in pares_textos:
    # Embedding 1
    resp1 = client.models.embed_content(
        model="gemini-embedding-2",
        contents=preparar_texto_embedding2(texto1)
    )
    emb1 = resp1.embeddings[0].values
    
    # Embedding 2
    resp2 = client.models.embed_content(
        model="gemini-embedding-2",
        contents=preparar_texto_embedding2(texto2)
    )
    emb2 = resp2.embeddings[0].values
    
    sim = similitud_coseno(emb1, emb2)
    resultados_2.append((texto1, texto2, sim))
    print(f"  '{texto1}' vs '{texto2}' → {sim:.4f}")

# ============================================
# COMPARACIÓN
# ============================================
print("\n" + "=" * 70)
print("📊 COMPARACIÓN DE MODELOS\n")
print(f"{'Par de textos':<50} {'001':<10} {'2.0':<10} {'Diferencia':<10}")
print("-" * 80)

for i, (t1, t2) in enumerate(pares_textos):
    sim_001 = resultados_001[i][2]
    sim_2 = resultados_2[i][2]
    diff = abs(sim_001 - sim_2)
    print(f"{t1 + ' vs ' + t2:<50} {sim_001:<10.4f} {sim_2:<10.4f} {diff:<10.4f}")

print("\n" + "=" * 70)
print("💡 Conclusiones:")
print("  - gemini-embedding-001: Más simple, solo texto, usa task_type")
print("  - gemini-embedding-2: Multimodal (texto+imagen+audio), requiere formato especial")
print("  - Ambos dan 3072 dimensiones pero NO son compatibles entre sí")
print("  - Para producción: elegir según el caso de uso")
print("\n✅ ¡Día 16 completido!")