import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURACIÓN DE NAVEGACIÓN (OPCIONAL) ---
try:
    import pyreadline3 as readline
except ImportError:
    pass


# =================================================
# CARGA FORZADA DEL .ENV
# =================================================

directorio_actual = Path(__file__).parent.absolute()
ruta_env = directorio_actual / ".env"

if ruta_env.exists():
    load_dotenv(dotenv_path=ruta_env, encoding="utf-8")
    print(f"✅ Archivo .env encontrado en: {ruta_env}")
else:
    print(f"❌ ERROR: No se encontró .env en {ruta_env}")
    print(f"Contenido de la carpeta: {os.listdir(directorio_actual)}")
    exit()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("❌ ERROR: Variables SUPABASE_URL o SUPABASE_KEY vacías.")
    exit()


# =================================================
# CONFIGURACIÓN GENERAL
# =================================================

OLLAMA_URL = "http://localhost:11434"


# =================================================
# CLIENTES
# =================================================

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=OLLAMA_URL
)

llm = ChatOllama(
    model="llama3.2",
    base_url=OLLAMA_URL,
    temperature=0.7
)


# =================================================
# PROMPT
# =================================================

prompt_template = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente experto. Responde SOLO usando el contexto. "
     "Si la respuesta no está en el contexto, di que no tienes esa información."),
    ("human",
     "Contexto:\n{contexto}\n\nPregunta: {pregunta}")
])


# =================================================
# BÚSQUEDA VECTORIAL
# =================================================

def buscar_contexto(pregunta, limite=5):

    try:
        vector_pregunta = embeddings.embed_query(pregunta)

        result = supabase.rpc(
            "match_documents",
            {
                "query_embedding": vector_pregunta,
                "match_threshold": 0.4,
                "match_count": limite
            }
        ).execute()

        return result.data

    except Exception as e:
        print(f"❌ Error en búsqueda: {e}")
        return []


# =================================================
# CHAT RAG
# =================================================

def chat():

    print("="*50)
    print("💬 CHAT RAG LOCAL - EDUARDO")
    print("="*50)
    print("Escribe /salir para terminar")

    while True:

        pregunta = input("\n📝 Tú: ").strip()

        if not pregunta:
            continue

        if pregunta.lower() == "/salir":
            print("👋 Cerrando chat")
            break

        print("🔎 Buscando contexto...")

        fragmentos = buscar_contexto(pregunta)

        if not fragmentos:
            print("🤖 No encontré información en tus documentos.")
            continue

        contexto = ""

        for i, frag in enumerate(fragmentos, 1):
            contexto += f"\n--- Fragmento {i} ---\n{frag['content']}\n"

        try:

            print("🧠 Generando respuesta...")

            chain = prompt_template | llm

            respuesta = chain.invoke({
                "contexto": contexto,
                "pregunta": pregunta
            })

            print(f"\n🤖 {respuesta.content}")

        except Exception as e:
            print(f"❌ Error con LLM: {e}")


# =================================================

if __name__ == "__main__":
    chat()