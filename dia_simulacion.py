import random
from collections import Counter

# Simulamos las probabilidades que daría un LLM para la siguiente palabra
# después del prompt: "El cielo está..."
probabilidades_base = {
    "azul": 0.50,      # muy probable
    "nublado": 0.25,   # probable
    "oscuro": 0.15,    # menos probable
    "verde": 0.05,     # raro
    "de queso": 0.03,  # muy raro (creativo/alucinación)
    "inexistente": 0.02  # extremadamente raro
}

def aplicar_temperature(probs, temperature):
    """Aplica temperature a las probabilidades (fórmula real de los LLMs)"""
    if temperature == 0:
        # Temperatura 0 = siempre el más probable
        return {k: 1.0 if v == max(probs.values()) else 0.0 
                for k, v in probs.items()}
    
    # Fórmula: p^(1/T) / sum(p^(1/T))
    ajustadas = {k: v ** (1/temperature) for k, v in probs.items()}
    total = sum(ajustadas.values())
    return {k: v/total for k, v in ajustadas.items()}

def muestrear(probs):
    """Elige una palabra según sus probabilidades"""
    palabras = list(probs.keys())
    pesos = list(probs.values())
    return random.choices(palabras, weights=pesos, k=1)[0]

# Simular 10 generaciones para cada temperature
print("Simulación: 'El cielo está...' → siguiente palabra\n")
print("=" * 70)

for temp in [0.0, 0.3, 0.7, 1.0, 1.5, 2.0]:
    probs_ajustadas = aplicar_temperature(probabilidades_base, temp)
    
    resultados = []
    for _ in range(20):
        palabra = muestrear(probs_ajustadas)
        resultados.append(palabra)
    
    conteo = Counter(resultados)
    
    print(f"\n Temperature = {temp}")
    print(f"   Distribución de probabilidades ajustada:")
    for palabra, prob in sorted(probs_ajustadas.items(), 
                                 key=lambda x: -x[1]):
        barra = "█" * int(prob * 40)
        print(f"     {palabra:12s} {prob:.3f} {barra}")
    
    print(f"   Resultados de 20 generaciones:")
    for palabra, count in conteo.most_common():
        print(f"     '{palabra}': {count} veces")

print("\n" + "=" * 70)
print(" Conclusión:")
print("  - Temp baja (0.0-0.3): siempre 'azul' (determinista)")
print("  - Temp media (0.7):   mezcla de 'azul' y 'nublado' (balanceado)")
print("  - Temp alta (1.5+):   aparece 'verde', 'queso' (creativo/alucina)")