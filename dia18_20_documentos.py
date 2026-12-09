import chromadb
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
client_ia = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🗄️  Día 18: Cargar 20 documentos en ChromaDB")
print("=" * 70)

# Base de datos persistente (esta vez se guarda en disco)
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Crear o recuperar colección
collection = chroma_client.get_or_create_collection(name="conocimiento_general")

# ============================================
# 20 documentos de ejemplo (varios temas)
# ============================================
documentos = [
    # Programación
    "Python es un lenguaje interpretado, ideal para IA y data science",
    "JavaScript domina el desarrollo web frontend y backend con Node.js",
    "Rust ofrece memoria segura sin garbage collector, ideal para sistemas",
    "Go es excelente para microservicios por su concurrencia simple",
    # IA/ML
    "Los LLMs se entrenan con trillones de tokens de texto",
    "La atención multi-cabeza permite mirar el contexto desde varios ángulos",
    "BERT es un encoder bidireccional usado para clasificación de texto",
    "GPT es un decoder autoregresivo usado para generación de texto",
    # Bases de datos
    "PostgreSQL es una base de datos relacional con soporte para JSON",
    "MongoDB es una base NoSQL orientada a documentos",
    "Redis es una base de datos en memoria para caché y sesiones",
    "Cassandra maneja datos distribuidos a gran escala",
    # DevOps
    "Docker empaqueta aplicaciones en contenedores aislados",
    "Kubernetes orquesta contenedores en producción",
    "CI/CD automatiza el despliegue de código a producción",
    "Terraform permite infraestructura como código",
    # Web
    "React usa un virtual DOM para renderizado eficiente",
    "Next.js combina SSR y SSG para aplicaciones modernas",
    "HTTP/3 usa QUIC sobre UDP para conexiones más rápidas",
    "GraphQL permite consultar solo los campos necesarios"
]

# Metadatos para filtrado
metadatos = [
    {"categoria": "programacion"}, {"categoria": "programacion"},
    {"categoria": "programacion"}, {"categoria": "programacion"},
    {"categoria": "ia"}, {"categoria": "ia"}, {"categoria": "ia"}, {"categoria": "ia"},
    {"categoria": "bases"}, {"categoria": "bases"}, {"categoria": "bases"}, {"categoria": "bases"},
    {"categoria": "devops"}, {"categoria": "devops"}, {"categoria": "devops"}, {"categoria": "devops"},
    {"categoria": "web"}, {"categoria": "web"}, {"categoria": "web"}, {"categoria": "web"}
]

ids = [f"doc_{i}" for i in range(len(documentos))]

# ============================================
# Generar embeddings en batch
# ============================================
print(f"\n🧠 Generando {len(documentos)} embeddings...\n")

resultado = client_ia.models.embed_content(
    model="gemini-embedding-001",
    contents=documentos,
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
)
embeddings = [emb.values for emb in resultado.embeddings]

print(f"✅ Embeddings generados ({len(embeddings[0])} dimensiones)\n")

# Insertar
collection.add(
    embeddings=embeddings,
    documents=documentos,
    metadatas=metadatos,
    ids=ids
)

print(f"✅ {collection.count()} documentos en la base\n")

# ============================================
# Búsqueda semántica con filtros
# ============================================
print("=" * 70)
print("🔍 Búsquedas:\n")

def buscar(query: str, filtro_categoria: str = None, n: int = 3):
    """Busca documentos similares, opcionalmente filtrando por categoría"""
    # Embedding del query
    resp = client_ia.models.embed_content(
        model="gemini-embedding-001",
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_emb = resp.embeddings[0].values
    
    # Construir filtro
    where = {"categoria": filtro_categoria} if filtro_categoria else None
    
    resultados = collection.query(
        query_embeddings=[query_emb],
        n_results=n,
        where=where
    )
    
    print(f"❓ '{query}'" + (f" [categoría: {filtro_categoria}]" if filtro_categoria else ""))
    for doc, meta, dist in zip(
        resultados['documents'][0],
        resultados['metadatas'][0],
        resultados['distances'][0]
    ):
        sim = 1 - dist
        print(f"   [{sim:.4f}] [{meta['categoria']}] {doc}")
    print()

# Búsquedas de prueba
buscar("¿Qué lenguaje usar para web?")
buscar("¿Cómo entrenar modelos?", filtro_categoria="ia")
buscar("¿Qué base de datos para caché?", filtro_categoria="bases")
buscar("¿Cómo desplegar código?", filtro_categoria="devops")

print("=" * 70)
print("💡 Observa:")
print("  - Los filtros por metadatos reducen el espacio de búsqueda")
print("  - La base es PERSISTENTE (se guarda en ./chroma_db)")
print("  - Puedes reabrir la colección sin re-embeddings")
print("\n✅ ¡Día 18 completido!")