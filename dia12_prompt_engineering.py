import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
modelo = "gemini-3.5-flash-lite"

def llamar_ia(prompt: str) -> str:
    """Función helper para llamar a Gemini"""
    respuesta = client.models.generate_content(
        model=modelo,
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=500
        )
    )
    return respuesta.text

print("🎯 Día 12: Prompt Engineering")
print("=" * 70)

# ============================================
# ITERACIÓN 1: Zero-shot (prompt básico)
# ============================================
print("\n📝 ITERACIÓN 1: Zero-shot (sin ejemplos)")
print("-" * 70)

prompt_v1 = "Clasifica este texto como positivo o negativo: 'El producto llegó tarde y roto'"

print(f"Prompt: {prompt_v1}\n")
respuesta_v1 = llamar_ia(prompt_v1)
print(f"Respuesta:\n{respuesta_v1}\n")

# ============================================
# ITERACIÓN 2: Few-shot (con ejemplos)
# ============================================
print("\n📝 ITERACIÓN 2: Few-shot (con ejemplos)")
print("-" * 70)

prompt_v2 = """Clasifica el sentimiento de estos textos como POSITIVO, NEGATIVO o NEUTRO.

Ejemplos:
Texto: "Me encantó el servicio, muy rápido" → POSITIVO
Texto: "Terrible experiencia, no lo recomiendo" → NEGATIVO
Texto: "El paquete llegó el martes" → NEUTRO

Texto a clasificar: "El producto llegó tarde y roto, pero el vendedor fue amable al responder"

Sentimiento:"""

print(f"Prompt:\n{prompt_v2}\n")
respuesta_v2 = llamar_ia(prompt_v2)
print(f"Respuesta:\n{respuesta_v2}\n")

# ============================================
# ITERACIÓN 3: Chain-of-Thought + Delimitadores
# ============================================
print("\n📝 ITERACIÓN 3: Chain-of-Thought + Delimitadores")
print("-" * 70)

texto_a_analizar = """
Reseña de cliente:
"Pedí el producto el 1 de diciembre y llegó el 15, dos semanas tarde. 
Cuando lo abrí, la caja estaba golpeada y el producto tenía un rayón. 
Contacté al vendedor y me respondió en 2 horas ofreciendo un reembolso 
completo o un reemplazo. Al final acepté el reemplazo y llegó en 3 días 
en perfectas condiciones. El servicio al cliente fue excelente."
"""

prompt_v3 = f"""Analiza la siguiente reseña de cliente.

RESEÑA:
\"\"\"
{texto_a_analizar}
\"\"\"

Instrucciones:
1. Primero, identifica los aspectos POSITIVOS y NEGATIVOS mencionados.
2. Luego, piensa paso a paso: ¿qué aspecto pesa más en la experiencia general?
3. Finalmente, da un veredicto: ¿el cliente quedó SATISFECHO o INSATISFECHO?

Formato de respuesta:
- Aspectos positivos: [lista]
- Aspectos negativos: [lista]
- Razonamiento: [explicación paso a paso]
- Veredicto final: [SATISFECHO/INSATISFECHO]"""

print(f"Prompt:\n{prompt_v3}\n")
respuesta_v3 = llamar_ia(prompt_v3)
print(f"Respuesta:\n{respuesta_v3}\n")

print("=" * 70)
print("✅ ¡Día 12 completido! Ya dominas las 4 técnicas de prompt engineering")