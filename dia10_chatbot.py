import os
from google import genai
from dotenv import load_dotenv

# Cargar API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ No se encontró GEMINI_API_KEY en .env")
    exit()

# Crear cliente
client = genai.Client(api_key=api_key)
modelo = "gemini-3.5-flash-lite"

# Instrucciones del sistema (personalidad del bot)
system_prompt = """Eres un asistente de IA llamado "BroBot" que ayuda a programadores.
Responde en español, de forma clara y concisa.
Si no sabes algo, dilo honestamente."""

print("🤖 BroBot - Tu asistente de programación")
print("=" * 60)
print("Escribe 'salir' para terminar\n")

# Historial de conversación (memoria)
historial = []

while True:
    # Input del usuario
    user_input = input("👤 Tú: ").strip()
    
    if user_input.lower() in ['salir', 'exit', 'quit']:
        print("\n👋 ¡Hasta luego!")
        break
    
    if not user_input:
        continue
    
    # Agregar mensaje del usuario al historial
    historial.append({"role": "user", "parts": [user_input]})
    
    try:
        # ✅ CON STREAMING (respuesta en tiempo real)
        print("\n🤖 BroBot: ", end="", flush=True)
        
        respuesta = client.models.generate_content_stream(
            model=modelo,
            contents=historial,
            config=genai.types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.7,
                max_output_tokens=500
            )
        )
        
        # Imprimir palabra por palabra
        respuesta_completa = ""
        for chunk in respuesta:
            if chunk.text:
                print(chunk.text, end="", flush=True)
                respuesta_completa += chunk.text
        
        print("\n")  # Salto de línea al final
        
        # Agregar respuesta del asistente al historial
        historial.append({"role": "model", "parts": [respuesta_completa]})
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        historial.pop()  # Remover el último mensaje si falló

print("\n" + "=" * 60)
print("💡 Historial de la conversación guardado en memoria")
print(f"   Total de mensajes: {len(historial)}")