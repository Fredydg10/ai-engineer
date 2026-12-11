import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from duckduckgo_search import DDGS

load_dotenv()

print("🤖 Día 23: Agente con Tools")
print("=" * 70)

# ============================================
# 1. DEFINIR LAS HERRAMIENTAS
# ============================================

def calcular(expresion: str) -> str:
    """Evalúa una expresión matemática de forma segura"""
    try:
        # Solo permitir caracteres matemáticos (seguridad básica)
        permitidos = set("0123456789+-*/(). ")
        if not all(c in permitidos for c in expresion):
            return "Error: expresión no válida"
        resultado = eval(expresion)
        return f"{expresion} = {resultado}"
    except Exception as e:
        return f"Error: {e}"

def buscar_web(query: str) -> str:
    """Busca en DuckDuckGo y devuelve los primeros resultados"""
    try:
        with DDGS() as ddgs:
            resultados = list(ddgs.text(query, max_results=3))
            if not resultados:
                return "No encontré resultados"
            texto = "\n".join([f"- {r['title']}: {r['body']}" for r in resultados])
            return texto
    except Exception as e:
        return f"Error al buscar: {e}"

# Crear objetos Tool (con descripción para que el agente sepa cuándo usarlas)
tools = [
    Tool(
        name="Calculadora",
        func=calcular,
        description="Útil para hacer cálculos matemáticos. Input: expresión matemática como '245 * 38'"
    ),
    Tool(
        name="BusquedaWeb",
        func=buscar_web,
        description="Útil para buscar información actual en internet. Input: query de búsqueda"
    ),
]

# ============================================
# 2. CREAR EL LLM
# ============================================
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

# ============================================
# 3. CREAR EL PROMPT ReAct
# ============================================
prompt = PromptTemplate.from_template("""Responde la pregunta usando las herramientas disponibles.

{tools}

Usa este formato:

Question: la pregunta a responder
Thought: tu razonamiento sobre qué hacer
Action: una de [{tool_names}]
Action Input: el input para la acción
Observation: el resultado de la acción
... (puedes repetir Thought/Action/Observation)
Thought: ya tengo la respuesta final
Final Answer: la respuesta final en español

Question: {input}
Thought: {agent_scratchpad}""")

# ============================================
# 4. CREAR Y EJECUTAR EL AGENTE
# ============================================
agent = create_react_agent(llm, tools, prompt)
ejecutor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # Muestra el razonamiento paso a paso
    handle_parsing_errors=True,
    max_iterations=5
)

# ============================================
# 5. PROBAR EL AGENTE
# ============================================
print("\n🧪 Prueba 1: Solo cálculo\n")
respuesta = ejecutor.invoke({
    "input": "¿Cuánto es 245 * 38 más 100?"
})
print(f"\n💬 FINAL: {respuesta['output']}\n")

print("=" * 70)
print("\n🧪 Prueba 2: Solo búsqueda\n")
respuesta = ejecutor.invoke({
    "input": "¿Quién ganó el mundial de fútbol 2022?"
})
print(f"\n💬 FINAL: {respuesta['output']}\n")

print("=" * 70)
print("\n🧪 Prueba 3: Las 2 herramientas combinadas\n")
respuesta = ejecutor.invoke({
    "input": "¿Cuánto es 245 * 38? Y aparte, ¿quién es el presidente de Argentina actualmente?"
})
print(f"\n💬 FINAL: {respuesta['output']}\n")

print("=" * 70)
print("✅ ¡Día 23 completido!")