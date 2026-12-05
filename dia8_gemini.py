import os
from google import genai
from dotenv import load_dotenv

# Cargar variables del archivo .env
load_dotenv()

# Configurar la API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: No se encontró GEMINI_API_KEY en el archivo .env")
    exit()

# Crear cliente con el nuevo SDK
client = genai.Client(api_key=api_key)

# ✅ MODELO ACTUALIZADO (Diciembre 2026)
modelo = "gemini-3.5-flash-lite"

# Comparar diferentes temperaturas
temperaturas = [0.0, 0.5, 1.0]
prompt = "Explica en 1 frase qué es un transformer en IA"

print(f"🤖 Modelo: {modelo}")
print(f"📝 Prompt: {prompt}\n")
print("=" * 70)

for temp in temperaturas:
    respuesta = client.models.generate_content(
        model=modelo,
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            temperature=temp,
            max_output_tokens=100
        )
    )
    
    print(f"\n🌡️  Temperature {temp}:")
    print(f"   → {respuesta.text}")

print("\n" + "=" * 70)
print("✅ ¡Día 8 completado! Ya sabes llamar a una API de LLM")