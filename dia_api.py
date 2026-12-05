import json
from pathlib import Path

import requests

# 1. GET básico - obtener datos de una API pública
def obtener_usuario():
    url = "https://jsonplaceholder.typicode.com/users/1"
    try:
        respuesta = requests.get(url, timeout=5)
    except requests.exceptions.Timeout:
        print("Error: la API tardó más de 5 segundos en responder.")
        return

    # Siempre verifica el status
    respuesta.raise_for_status()
    
    data = respuesta.json()
    ruta_usuarios = Path(__file__).with_name("usuarios.json")
    with ruta_usuarios.open("w", encoding="utf-8") as archivo:
        json.dump(data, archivo, indent=4, ensure_ascii=False)

    print(f"Usuario: {data['name']}")
    print(f"Email: {data['email']}")
    print(f"Ciudad: {data['address']['city']}")
    print(f"Datos guardados en: {ruta_usuarios.name}")

# 2. GET con parámetros
def buscar_posts(usuario_id: int):
    url = "https://jsonplaceholder.typicode.com/posts"
    params = {"userId": usuario_id}
    try:
        respuesta = requests.get(url, params=params, timeout=5)
    except requests.exceptions.Timeout:
        print("Error: la API tardó más de 5 segundos en responder.")
        return

    posts = respuesta.json()
    
    print(f"\nPosts del usuario {usuario_id}:")
    for post in posts[:3]:  # solo los primeros 3
        print(f"  - {post['title'][:50]}...")

# 3. POST - enviar datos
def crear_post():
    url = "https://jsonplaceholder.typicode.com/posts"
    payload = {
        "title": "Mi primer post de AI Engineer",
        "body": "Aprendiendo Python para IA",
        "userId": 1
    }
    try:
        respuesta = requests.post(url, json=payload, timeout=5)
    except requests.exceptions.Timeout:
        print("Error: la API tardó más de 5 segundos en responder.")
        return

    print(f"\nPost creado con ID: {respuesta.json()['id']}")

# Ejecutar
if __name__ == "__main__":
    obtener_usuario()
    buscar_posts(1)
    crear_post()