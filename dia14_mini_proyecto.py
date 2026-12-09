import os
import json
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
modelo = "gemini-3.5-flash-lite"

print("🚀 Día 14: Mini-Proyecto - Chatbot Documental")
print("=" * 70)

# Documento de ejemplo (puedes reemplazarlo con cualquier texto)
documento = """
POLÍTICA DE DEVOLUCIONES - TIENDA TECHSTORE

1. Plazo de devolución: 30 días desde la compra.
2. Condiciones: El producto debe estar en su empaque original.
3. Reembolso: Se procesa en 5-7 días hábiles.
4. Excepciones: No se aceptan devoluciones de software abierto o productos personalizados.
5. Costo de envío: El cliente paga el envío de devolución.
6. Contacto: devoluciones@techstore.com o +51 123 456 789
"""

print("📄 Documento cargado: Política de Devoluciones\n")
print("Escribe 'salir' para terminar\n")

system_prompt = f"""Eres un asistente que responde preguntas sobre documentos.
Usa SOLO la información del documento proporcionado.

DOCUMENTO:
\"\"\"
{documento}
\"\"\"

REGLAS:
1. Responde en formato JSON válido
2. Si la respuesta está en el documento, incluye "encontrado": true
3. Si no está, incluye "encontrado": false y sugiere contactar soporte
4. Incluye siempre un campo "respuesta" con la explicación
5. No inventes información

Formato JSON:
{{
  "encontrado": true/false,
  "respuesta": "explicación clara",
  "fuente": "cita del documento si aplica",
  "contacto_soporte": "email o teléfono si no se encontró"
}}"""

historial = [{"role": "user", "parts": [system_prompt]}]

while True:
    pregunta = input("❓ Tu pregunta: ").strip()
    
    if pregunta.lower() in ['salir', 'exit']:
        print("\n👋 ¡Hasta luego!")
        break
    
    if not pregunta:
        continue
    
    historial.append({"role": "user", "parts": [pregunta]})
    
    try:
        respuesta = client.models.generate_content(
            model=modelo,
            contents=historial,
            config=genai.types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=500
            )
        )
        
        texto = respuesta.text.strip()
        
        # Limpiar markdown si existe
        if texto.startswith("```"):
            texto = texto.split("\n", 1)[1]
            texto = texto.rsplit("```", 1)[0]
        
        datos = json.loads(texto)
        
        print(f"\n🤖 Respuesta estructurada:")
        print(json.dumps(datos, indent=2, ensure_ascii=False))
        
        if datos.get("encontrado"):
            print(f"\n✅ Información encontrada en el documento")
        else:
            print(f"\n⚠️  No se encontró en el documento")
            print(f"📧 Contacta: {datos.get('contacto_soporte', 'soporte@techstore.com')}")
        
        historial.append({"role": "model", "parts": [texto]})
        print()
        
    except json.JSONDecodeError:
        print(f"\n❌ Error: La respuesta no es JSON válido")
        print(f"Raw: {respuesta.text}\n")
    except Exception as e:
        print(f"\n❌ Error: {e}\n")

print("\n" + "=" * 70)
print("✅ ¡Día 14 completido! Mini-proyecto integrado")