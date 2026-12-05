import asyncio
import json
import httpx
import time

# URL de la API pública de prueba
BASE_URL = "https://jsonplaceholder.typicode.com/users"

# --- FORMA 1: Sincrónica (La vieja escuela) ---
def obtener_usuarios_sync(ids: list[int]):
    print("\n Iniciando peticiones SYNC...")
    inicio = time.time()
    
    with httpx.Client() as client:
        for user_id in ids:
            respuesta = client.get(f"{BASE_URL}/{user_id}")
            data = respuesta.json()
            print(f"  Obtenido: {data['name']}")
            
    print(f" Tiempo SYNC: {time.time() - inicio:.2f} segundos\n")

# --- FORMA 2: Asincrónica (La forma AI Engineer) ---
async def obtener_usuario_async(client: httpx.AsyncClient, user_id: int):
    respuesta = await client.get(f"{BASE_URL}/{user_id}")
    data = respuesta.json()
    return data

async def obtener_usuarios_async(ids: list[int]):
    print("\n Iniciando peticiones ASYNC...")
    inicio = time.time()
    
    # Creamos un cliente asíncrono
    async with httpx.AsyncClient() as client:
        # Creamos una lista de tareas (promesas)
        tareas = [obtener_usuario_async(client, uid) for uid in ids]
        
        # asyncio.gather ejecuta TODAS las tareas en paralelo
        usuarios = await asyncio.gather(*tareas)

        with open("usuarios.json", "w", encoding="utf-8") as archivo:
            json.dump(usuarios, archivo, indent=4, ensure_ascii=False)
        
        for usuario in usuarios:
            print(f"  Obtenido: {usuario['name']}")
            
    print(f" Tiempo ASYNC: {time.time() - inicio:.2f} segundos\n")

# --- Ejecutar todo ---
async def main():
    # Vamos a pedir 5 usuarios
    ids_a_pedir = [1, 2, 3, 4, 5]
    
    obtener_usuarios_sync(ids_a_pedir)
    await obtener_usuarios_async(ids_a_pedir)

if __name__ == "__main__":
    # Para correr código async, necesitamos un event loop
    asyncio.run(main())