import os
import json
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
modelo = "gemini-3.5-flash-lite"

print("📊 Día 13: Salidas Estructuradas (JSON)")
print("=" * 70)

# Texto desordenado con información
texto_desordenado = """
Hola, soy Carlos Mendoza. Mi correo es carlos.mendoza@empresa.com 
y mi teléfono es +51 987 654 321. Trabajo como ingeniero de software 
en Lima, Perú. Tengo 5 años de experiencia en Python y machine learning.
Mi salario esperado es $3000 USD mensuales.
"""

# ============================================
# PROMPT para extraer datos en JSON
# ============================================
prompt = f"""Extrae la siguiente información del texto y devuélvela en formato JSON válido.

TEXTO:
\"\"\"
{texto_desordenado}
\"\"\"

Información a extraer:
- nombre (string)
- email (string)
- telefono (string)
- puesto (string)
- ciudad (string)
- pais (string)
- años_experiencia (número)
- habilidades (lista de strings)
- salario_esperado (número en USD)

REGLAS IMPORTANTES:
1. Responde SOLO con JSON válido, sin texto adicional
2. No uses markdown (sin ```json ... ```)
3. Si no encuentras un dato, usa null
4. Los números deben ser números, no strings

JSON:"""

print("📝 Texto de entrada:")
print(texto_desordenado)
print("\n🤖 Extrayendo datos...\n")

try:
    respuesta = client.models.generate_content(
        model=modelo,
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            temperature=0.0,  # 0 para máxima precisión
            max_output_tokens=500
        )
    )
    
    texto_respuesta = respuesta.text.strip()
    
    # Limpiar si el modelo añade ```json ... ```
    if texto_respuesta.startswith("```"):
        texto_respuesta = texto_respuesta.split("\n", 1)[1]  # Quitar primera línea
        texto_respuesta = texto_respuesta.rsplit("```", 1)[0]  # Quitar última línea
    
    # Parsear el JSON
    datos = json.loads(texto_respuesta)
    
    print("✅ JSON extraído correctamente:\n")
    print(json.dumps(datos, indent=2, ensure_ascii=False))
    
    # Usar los datos en código
    print("\n" + "=" * 70)
    print("💡 Usando los datos en código:\n")
    print(f"👤 Nombre: {datos['nombre']}")
    print(f"📧 Email: {datos['email']}")
    print(f"📱 Teléfono: {datos['telefono']}")
    print(f"💼 Puesto: {datos['puesto']}")
    print(f"📍 Ubicación: {datos['ciudad']}, {datos['pais']}")
    print(f"⏰ Experiencia: {datos['años_experiencia']} años")
    print(f"🛠️  Habilidades: {', '.join(datos['habilidades'])}")
    print(f"💰 Salario esperado: ${datos['salario_esperado']} USD")
    
except json.JSONDecodeError as e:
    print(f"❌ Error al parsear JSON: {e}")
    print(f"\nRespuesta raw del modelo:\n{respuesta.text}")
except Exception as e:
    print(f"❌ Error: {e}")

print("\n" + "=" * 70)
print("✅ ¡Día 13 completido! Ya sabes extraer datos estructurados con LLMs")