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

print("🖼️  Análisis de imágenes con IA")
print("=" * 60)

# Verificar que la imagen existe
imagen_path = "imagen_prueba.jpg"

if not os.path.exists(imagen_path):
    print(f"❌ No se encontró {imagen_path}")
    print("   Descarga una imagen y guárdala con ese nombre")
    exit()

# Leer la imagen
with open(imagen_path, "rb") as f:
    imagen_bytes = f.read()

print(f"\n📷 Imagen: {imagen_path}")
print(f"   Tamaño: {len(imagen_bytes) / 1024:.1f} KB\n")

# Prompt para analizar la imagen
prompt = """Describe esta imagen en detalle. Incluye:
1. ¿Qué ves en la imagen?
2. ¿Qué colores predominan?
3. ¿Qué emoción o ambiente transmite?
4. Si hay personas o animales, descríbelos."""

print("🤖 Analizando imagen...\n")

try:
    # Enviar imagen + texto al modelo
    respuesta = client.models.generate_content(
        model=modelo,
        contents=[
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": imagen_bytes}}
        ],
        config=genai.types.GenerateContentConfig(
            temperature=0.5,
            max_output_tokens=1000
        )
    )
    
    print("📝 Descripción:\n")
    print(respuesta.text)
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\n💡 Tips:")
    print("   - Verifica que la imagen no sea muy grande (< 5MB)")
    print("   - Asegúrate de que el formato sea JPEG o PNG")

print("\n" + "=" * 60)
print("✅ ¡Día 11 completado! Ya sabes usar APIs multimodales")