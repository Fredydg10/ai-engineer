# ¿Qué es un Transformer?

Un transformer es una arquitectura de red neuronal que usa **self-attention** 
para procesar texto. En lugar de leer palabra por palabra en secuencia, 
analiza todas las palabras a la vez y calcula qué tan relacionadas están 
entre sí.

Esto permite:
1. Procesamiento en paralelo (más rápido)
2. Entender contexto largo (no olvida el inicio de la frase)
3. Capturar relaciones complejas entre palabras

Los LLMs como GPT-4 son transformers tipo "decoder-only": 
generan texto token por token, prediciendo el siguiente más probable.