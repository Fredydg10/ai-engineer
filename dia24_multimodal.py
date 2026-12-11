import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("🎨 Día 24: Multimodal (Audio + Imagen)")
print("=" * 70)

# ============================================
# PARTE 1: TRANSCRIPCIÓN DE AUDIO (STT)
# ============================================
audio_path = "audio_prueba.mp3"

if os.path.exists(audio_path):
    print(f"\n🎤 Transcribiendo: {audio_path}")
    print(f"   Tamaño: {os.path.getsize(audio_path) / 1024:.1f} KB\n")
    
    # Detectar formato
    ext = audio_path.split(".")[-1].lower()
    mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4"}.get(ext, "audio/mpeg")
    
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    
    respuesta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            {"text": "Transcribe este audio literalmente. Si hay varias personas, identifica quién habla."},
            types.Part.from_bytes(data=audio_bytes, mime_type=mime)
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=2000
        )
    )
    
    print("📝 TRANSCRIPCIÓN:\n")
    print(respuesta.text)
else:
    print(f"\n⚠️  No encuentro {audio_path}")
    print("   Graba un audio corto o descarga uno")

# ============================================
# PARTE 2: ANÁLISIS AVANZADO DE AUDIO
# ============================================
if os.path.exists(audio_path):
    print("\n" + "=" * 70)
    print("🧠 Análisis semántico del audio\n")
    
    respuesta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            {"text": """Analiza este audio y dame:
1. Resumen en 2 líneas
2. Temas principales (lista)
3. Sentimiento general (positivo/neutro/negativo)
4. Palabras clave"""},
            types.Part.from_bytes(data=audio_bytes, mime_type=mime)
        ],
        config=types.GenerateContentConfig(temperature=0.3)
    )
    
    print(respuesta.text)

# ============================================
# PARTE 3: GENERACIÓN DE IMAGEN (Texto→Imagen)
# ============================================
print("\n" + "=" * 70)
print("🖼️  Generando imagen con Gemini\n")

try:
    respuesta_imagen = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=[
            "Una ilustración minimalista de un robot programando en Python, "
            "estilo flat design, colores azul y naranja"
        ],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"]
        )
    )
    
    # Guardar la imagen
    for part in respuesta_imagen.parts:
        if part.inline_data:
            with open("imagen_generada.png", "wb") as f:
                f.write(part.inline_data.data)
            print("✅ Imagen guardada como: imagen_generada.png")
            break
    
except Exception as e:
    print(f"⚠️  Error generando imagen: {e}")
    print("   (Esto puede fallar si el modelo de imágenes no está disponible en tu tier gratuito)")

# ============================================
# PARTE 4: BONUS - TTS (Texto→Audio)
# ============================================
print("\n" + "=" * 70)
print("🔊 Generando voz con TTS\n")

try:
    tts_client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=types.HttpOptions(api_version="v1beta")
    )
    respuesta_tts = tts_client.models.generate_content(
        model="gemini-3.8-flash-tts",
        contents="Hola, soy un asistente de IA generado con Gemini. Estoy aprendiendo a hablar.",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                )
            )
        )
    )
    
    for part in respuesta_tts.parts:
        if part.inline_data:
            with open("voz_generada.wav", "wb") as f:
                f.write(part.inline_data.data)
            print("✅ Audio guardado como: voz_generada.wav")
            break
    
except Exception as e:
    print(f"⚠️  TTS no disponible: {e}")
    print("   (Puede requerir tier de pago, no es crítico para el roadmap)")

print("\n" + "=" * 70)
print("💡 Resumen multimodal:")
print("  - Audio→Texto: Gemini lo hace gratis (alternativa a Whisper)")
print("  - Texto→Imagen: Gemini 2.5 Flash Image")
print("  - Texto→Audio: Gemini 3.8 Flash TTS (con voces predefinidas)")
print("  - Video→Texto: Mismo patrón, mime_type='video/mp4'")
print("\n✅ ¡Día 24 completido!")