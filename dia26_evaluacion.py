import chromadb
from google import genai
from google.genai import types
import os
import time
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("📊 Día 26: Evaluación del RAG")
print("=" * 70)

# ============================================
# 1. Cargar el RAG del Día 21
# ============================================
with open("mis_apuntes.txt", "r", encoding="utf-8") as f:
    texto_completo = f.read()

chunks = texto_completo.split("\n\n")
chunks = [c.strip() for c in chunks if len(c.strip()) > 20]

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="mis_apuntes")

# Verificar si ya está indexado
if collection.count() == 0:
    print("🧠 Indexando apuntes...")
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
else:
    print(f"✅ Base cargada ({collection.count()} bloques)")

# ============================================
# 2. Dataset de evaluación (10 preguntas)
# ============================================
dataset = [
    {"pregunta": "¿Qué es RAG?", "esperada": "Retrieval Augmented Generation"},
    {"pregunta": "¿Para qué sirve async?", "esperada": "llamar LLMs en paralelo"},
    {"pregunta": "¿Cuántas técnicas de prompt engineering hay?", "esperada": "4"},
    {"pregunta": "¿Qué es temperature 0?", "esperada": "determinista"},
    {"pregunta": "¿Qué es un embedding?", "esperada": "vector"},
    {"pregunta": "¿Qué base de datos vectorial usamos?", "esperada": "ChromaDB"},
    {"pregunta": "¿Qué es LoRA?", "esperada": "fine-tuning eficiente"},
    {"pregunta": "¿Cuál es la capital de Perú?", "esperada": "NO_DEBERIA_SABER"},  # Trampa
    {"pregunta": "¿Qué es few-shot?", "esperada": "ejemplos"},
    {"pregunta": "¿Qué modelo usamos para embeddings?", "esperada": "gemini-embedding"},
]

print(f"\n📋 Dataset: {len(dataset)} preguntas\n")

# ============================================
# 3. Evaluar cada pregunta
# ============================================
def evaluar(pregunta: str) -> dict:
    """Evalúa una pregunta y retorna métricas"""
    inicio = time.time()
    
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
    contexto = "\n\n".join(resultados['documents'][0])
    
    # Generation
    prompt = f"""Responde basándote SOLO en este contexto. Si no está, di "No sé".

Contexto: {contexto}

Pregunta: {pregunta}

Respuesta:"""
    
    respuesta = client_ia.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=200)
    )
    
    tiempo = time.time() - inicio
    
    return {
        "respuesta": respuesta.text,
        "contexto_recuperado": contexto[:200],
        "tiempo": tiempo
    }

# ============================================
# 4. Ejecutar evaluación
# ============================================
resultados = []
correctas = 0
no_sabe = 0

for i, item in enumerate(dataset, 1):
    print(f"\n❓ Pregunta {i}: {item['pregunta']}")
    print(f"   Esperada: {item['esperada']}")
    
    eval_result = evaluar(item['pregunta'])
    
    respuesta = eval_result['respuesta'].lower()
    esperada = item['esperada'].lower()
    
    # Verificar si la respuesta contiene la palabra clave
    if item['esperada'] == "NO_DEBERIA_SABER":
        if "no sé" in respuesta or "no tengo" in respuesta:
            correctas += 1
            no_sabe += 1
            print(f"   ✅ Correcto: Dijo que no sabe (no alucinó)")
        else:
            print(f"   ❌ Incorrecto: Alucinó una respuesta")
    elif esperada in respuesta:
        correctas += 1
        print(f"   ✅ Correcto")
    else:
        print(f"   ❌ Incorrecto")
    
    print(f"   Respuesta: {eval_result['respuesta'][:100]}...")
    print(f"   Tiempo: {eval_result['tiempo']:.2f}s")
    
    resultados.append(eval_result)

# ============================================
# 5. Resumen de métricas
# ============================================
tiempo_total = sum(r['tiempo'] for r in resultados)
tiempo_promedio = tiempo_total / len(resultados)

print("\n" + "=" * 70)
print("📊 MÉTRICAS FINALES")
print("=" * 70)
print(f"✅ Precisión: {correctas}/{len(dataset)} = {correctas/len(dataset)*100:.1f}%")
print(f"🎯 No alucinó en trampas: {no_sabe}/1")
print(f"⏱️  Latencia promedio: {tiempo_promedio:.2f}s")
print(f"💰 Costo estimado: ~${len(dataset) * 0.0001:.4f} (embeddings + LLM)")

print("\n💡 Interpretación:")
if correctas/len(dataset) >= 0.8:
    print("  🟢 Excelente RAG (>80% precisión)")
elif correctas/len(dataset) >= 0.6:
    print("  🟡 RAG aceptable (60-80%), se puede mejorar")
else:
    print("  🔴 RAG necesita mejoras (<60%)")

print("\n✅ ¡Día 26 completido!")