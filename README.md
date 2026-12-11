
# 🤖 AI Engineer Roadmap - 28 Días

**Roadmap completo para convertirse en AI Engineer** siguiendo el roadmap de [roadmap.sh](https://roadmap.sh/ai-engineer).

![Status](https://img.shields.io/badge/Status-Completado-green)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![Last Update](https://img.shields.io/badge/Last_Update-Diciembre_2026-red)

---

## 🎯 Objetivo

Aprender todas las habilidades necesarias para trabajar como **AI Engineer** en 28 días, desde los fundamentos de Python hasta el despliegue de sistemas de IA en producción.

---

## ✅ Estado del Proyecto

- [x] **Semana 1:** Fundamentos (Python, ML, Deep Learning, LLMs)
- [x] **Semana 2:** LLMs, APIs y Prompt Engineering
- [x] **Semana 3:** Embeddings, Bases Vectoriales y RAG
- [x] **Semana 4:** Frameworks, Agentes, Multimodal y Producción

**🎓 Roadmap completado el 12 de Diciembre de 2026**

---

## 🛠️ Tecnologías Utilizadas

### Lenguajes y Frameworks
- **Python 3.14** - Lenguaje principal
- **FastAPI** - API REST
- **LangChain** - Framework de IA
- **ChromaDB** - Base de datos vectorial

### APIs y Modelos
- **Google Gemini 3.5 Flash** - LLM principal
- **Google Gemini Embedding** - Modelos de embeddings
- **Hugging Face** - Modelos open source
- **DuckDuckGo Search** - Búsqueda web para agentes

### Herramientas
- **Git & GitHub** - Control de versiones
- **VS Code** - Editor de código
- **Draw.io** - Diagramas

---

## 🚀 Instalación y Uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/Fredydg10/ai-engineer-roadmap.git
cd ai-engineer-roadmap
```

### 2. Crear entorno virtual (opcional pero recomendado)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 3. Instalar dependencias

```bash
pip install google-genai python-dotenv chromadb langchain langchain-google-genai langchain-community fastapi uvicorn duckduckgo-search numpy scikit-learn
```

### 4. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto:

```env
GEMINI_API_KEY=tu_api_key_de_google_aqui
HUGGINGFACE_TOKEN=hf_tu_token_aqui
```

**Obtener API Keys:**
- Google Gemini: [aistudio.google.com](https://aistudio.google.com/app/apikey)
- Hugging Face: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 5. Ejecutar cualquier día

```bash
python dia21_rag_real.py
```

### 6. Ejecutar la API (Día 27)

```bash
python dia27_api.py
```

Luego abre tu navegador en: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🎓 Skills Adquiridas

### Técnicas
- ✅ Python async y APIs REST
- ✅ Machine Learning básico
- ✅ Transformers y LLMs
- ✅ Prompt Engineering (zero-shot, few-shot, CoT, delimitadores)
- ✅ Embeddings y similitud coseno
- ✅ Bases de datos vectoriales (ChromaDB)
- ✅ RAG (Retrieval Augmented Generation)
- ✅ LangChain
- ✅ Agentes con ReAct y Tools
- ✅ Multimodal (audio, imagen, video, TTS)
- ✅ Evaluación de modelos (métricas, LLM-as-judge)
- ✅ FastAPI y despliegue
- ✅ Seguridad y ética en IA (prompt injection)

### Conceptos Clave
- Diferencia entre Fine-tuning, RAG y Prompt Engineering
- Cuándo usar cada técnica
- Costos y optimización
- Ética y sesgos en IA

---

## 📊 Proyectos Destacados

### 🤖 Chatbot con RAG (Día 21)
Sistema que responde preguntas basándose en apuntes personales usando embeddings y ChromaDB.

**Características:**
- Chunking inteligente por secciones
- Búsqueda semántica con similitud coseno
- Prevención de alucinaciones

### 🦜 Agente con Tools (Día 23)
Agente que decide automáticamente qué herramienta usar (calculadora + búsqueda web).

**Características:**
- Patrón ReAct (Reason + Act)
- Tools dinámicas
- Razonamiento visible

### 🚀 API REST con FastAPI (Día 27)
API profesional para el sistema RAG con documentación automática.

**Características:**
- Endpoints POST y GET
- Validación con Pydantic
- Swagger UI automático

---

## 📈 Métricas del Proyecto

- **28 días** de aprendizaje intensivo
- **28 scripts** funcionales
- **6 commits** en GitHub
- **4 semanas** de contenido
- **100%** del roadmap completado

---

## 🔒 Seguridad

⚠️ **IMPORTANTE:** Nunca subas tu archivo `.env` con las API keys a GitHub.

El archivo `.gitignore` ya está configurado para ignorar:
- `.env` y `.env.local`
- `chroma_db/` y bases de datos
- `.venv/` y entornos virtuales
- Archivos multimedia generados

---

## 🎯 Próximos Pasos

1. **Proyectos reales:** Construir 2-3 proyectos con datos reales
2. **Portfolio:** Crear un portfolio web mostrando estos proyectos
3. **LinkedIn:** Actualizar perfil con skills de AI Engineer
4. **Aplicar:** Buscar trabajos de "AI Engineer", "LLM Engineer", "RAG Developer"
5. **Seguir aprendiendo:** El campo evoluciona rápidamente

---

## 📚 Recursos Utilizados

- [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer) - Roadmap principal
- [Google AI Studio](https://aistudio.google.com) - API de Gemini
- [Hugging Face](https://huggingface.co) - Modelos open source
- [LangChain Docs](https://python.langchain.com) - Documentación
- [FastAPI Docs](https://fastapi.tiangolo.com) - Documentación

---

## 👤 Autor

**Fredy Villarreal**
- GitHub: [@Fredydg10](https://github.com/Fredydg10)
- Completado: Diciembre 2026

---

## 📄 Licencia

Este proyecto es educativo y de código abierto. Siéntete libre de usarlo para aprender.
