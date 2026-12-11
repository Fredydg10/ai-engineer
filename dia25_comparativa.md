# Fine-tuning vs RAG vs Prompt Engineering

## ¿Cuándo usar cada uno?

| Criterio | Prompt Engineering | RAG | Fine-tuning |
|----------|-------------------|-----|-------------|
| **Costo** | Gratis (solo API) | Medio (embeddings + vector DB) | Alto (entrenamiento) |
| **Tiempo de setup** | Minutos | Horas | Días/Semanas |
| **Datos privados** | ❌ No los usa | ✅ Los consulta | ✅ Los aprende |
| **Información actualizada** | ❌ Knowledge cutoff | ✅ Siempre fresca | ❌ Requiere re-entrenar |
| **Estilo/tone específico** | ⚠️ Limitado | ⚠️ Limitado | ✅ Excelente |
| **Precisión en dominio específico** | Media | Alta | Muy alta |
| **Alucinaciones** | Más frecuentes | Menos frecuentes | Menos frecuentes |
| **Mantenimiento** | Fácil | Medio | Difícil |

## Mi decisión como AI Engineer:

**Usa Prompt Engineering cuando:**
- Estás empezando
- La tarea es simple
- No tienes datos privados

**Usa RAG cuando:**
- Tienes documentos específicos (PDFs, bases de datos)
- Necesitas información actualizada
- Quieres reducir alucinaciones
- Es el 80% de los casos reales ✅

**Usa Fine-tuning cuando:**
- Necesitas un estilo/tone muy específico (ej: marca)
- RAG no es suficiente (tarea muy especializada)
- Tienes presupuesto y datos de calidad
- Quieres reducir latencia (modelo más pequeño especializado)

## ¿Qué es LoRA?

LoRA (Low-Rank Adaptation) es una técnica de fine-tuning eficiente.
En lugar de re-entrenar TODOS los parámetros del modelo (billones),
solo entrena una pequeña parte (millones).

**Analogía:** 
- Fine-tuning normal = Reescribir todo un libro
- LoRA = Añadir notas al margen (más rápido, más barato)

**Costos aproximados (Diciembre 2026):**
- Fine-tuning GPT-4o: ~$25 por 1M tokens de entrenamiento
- LoRA en Llama 3 (local): Gratis (necesitas GPU potente)
- RAG: ~$0.01 por consulta (embeddings + LLM)