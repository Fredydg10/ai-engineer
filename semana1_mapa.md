# Semana 1: Fundamentos de AI Engineer

## 🐍 Python para IA (Días 1-2)
- Sintaxis básica: variables, funciones, listas, dicts
- APIs REST: GET (leer), POST (crear)
- JSON = dict en Python
- **Async** (httpx + asyncio.gather) → CLAVE para llamar LLMs en paralelo

## 📊 ML Básico (Días 3-4)
- Vectores = listas de números (embeddings)
- Similitud coseno = qué tan parecidos son 2 vectores (corazón de RAG)
- Train/Test split = 80% entrena, 20% prueba
- Overfitting = memorizar en vez de aprender

## 🧠 Deep Learning (Día 5)
- Redes neuronales: capas, pesos, forward/backward pass
- **Transformer** = self-attention (cada palabra mira a todas las demás)
- GPT-4, Claude = Decoder-only (generan texto)

## 🤖 LLMs (Día 6)
- Tokens = fragmentos de texto (~4 chars en inglés)
- Context window = límite de tokens (entrada + salida)
- Temperature: 0 = determinista, 1+ = creativo
- Top-p = nucleus sampling (alternativa a temperature)