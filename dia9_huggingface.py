import os
from huggingface_hub import login, HfApi
from dotenv import load_dotenv

# Cargar API key de Hugging Face
load_dotenv()
hf_token = os.getenv("HUGGINGFACE_TOKEN")

if not hf_token:
    print("Agrega HUGGINGFACE_TOKEN a tu .env")
    exit()

# Login (opcional pero recomendado)
login(token=hf_token)

# Crear cliente de la API
api = HfApi()

print("Explorando Hugging Face\n")
print("=" * 70)

# 1. Buscar modelos populares de texto
#  CORREGIDO: sin 'direction', solo 'sort' y 'limit'
print("Top 5 modelos más descargados:\n")
modelos_texto = api.list_models(
    sort="downloads",  # ordena por descargas (descendente por defecto)
    limit=5
)

for i, modelo in enumerate(modelos_texto, 1):
    print(f"  {i}. {modelo.id}")
    print(f"     ⬇️  Descargas: {modelo.downloads:,}")
    print(f"     ❤️  Likes: {modelo.likes}")
    print()

# 2. Buscar modelos específicos que conocemos
print("=" * 70)
print("Buscando modelos específicos:\n")

modelos_buscar = [
    "meta-llama/Llama-3.1-8B",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "google/gemma-2-9b-it"
]

for nombre in modelos_buscar:
    try:
        info = api.model_info(nombre)
        print(f"  ✅ {nombre}")
        print(f"     ⬇️  Descargas: {info.downloads:,}")
        print(f"     ❤️  Likes: {info.likes}")
        print()
    except Exception as e:
        print(f"  ❌ {nombre}: {e}\n")

# 3. Ver tu usuario
print("=" * 70)
print("Tu usuario de Hugging Face:\n")
try:
    user = api.whoami()
    print(f"  Usuario: {user['name']}")
    print(f"  Tipo: {user['type']}")
except Exception as e:
    print(f"  Error: {e}")

print("\n" + "=" * 70)
print("✅ ¡Día 9 completado!")