import os
from dotenv import load_dotenv
from supabase import create_client
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from tqdm import tqdm  # Barra de progreso visual
from pathlib import Path


# =========================================================
# CARGA DE CONFIGURACIÓN (.env)
# =========================================================

# Usamos Path(__file__) para asegurarnos de que Python
# encuentre el archivo .env aunque el script se ejecute
# desde otra carpeta.

env_path = Path(__file__).parent / ".env"

load_dotenv(dotenv_path=env_path, encoding="utf-8")


# =========================================================
# VARIABLES DEL PROYECTO
# =========================================================

# Carpeta donde pondrás los PDFs para indexar
PDF_FOLDER = "data"

# Credenciales de Supabase (vector database)
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# URL de Ollama
# host.docker.internal permite que un script en Windows
# se conecte a Ollama que corre dentro de Docker.
OLLAMA_URL = "http://host.docker.internal:11434"


# =========================================================
# VALIDACIÓN DE CREDENCIALES
# =========================================================

if not SUPABASE_URL or not SUPABASE_KEY:
    print(f"❌ ERROR: No se cargaron las credenciales desde {env_path}")
    exit()


# =========================================================
# INICIALIZACIÓN DE CLIENTES
# =========================================================

# Cliente de Supabase
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# Modelo de embeddings
# nomic-embed-text genera vectores de 768 dimensiones
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=OLLAMA_URL
)


# =========================================================
# FUNCIÓN PRINCIPAL: PROCESAR PDFs
# =========================================================

def procesar_pdfs():
    """
    Lee todos los PDFs en la carpeta 'data',
    los divide en fragmentos (chunks),
    genera embeddings y los guarda en Supabase.
    """

    # Crear carpeta si no existe
    if not os.path.exists(PDF_FOLDER):
        os.makedirs(PDF_FOLDER)
        print(f"📁 Carpeta '{PDF_FOLDER}' creada. Pon tus PDFs ahí.")
        return

    # Buscar archivos PDF
    pdfs = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]

    if not pdfs:
        print("📁 No hay PDFs en la carpeta 'data'")
        return

    print(f"📚 Encontrados {len(pdfs)} PDFs para procesar")


    # =========================================================
    # CONFIGURACIÓN DEL TEXT SPLITTER
    # =========================================================

    # Divide los documentos en fragmentos más pequeños
    # para mejorar la recuperación semántica en RAG.

    text_splitter = RecursiveCharacterTextSplitter(

        # Tamaño del fragmento
        chunk_size=1000,

        # Superposición entre fragmentos
        # mejora continuidad del contexto
        chunk_overlap=100,

        # Función para medir longitud
        length_function=len,

        # Separadores jerárquicos
        separators=["\n\n", "\n", " ", ""]
    )


    total_chunks = 0


    # =========================================================
    # PROCESAR CADA PDF
    # =========================================================

    for pdf_file in pdfs:

        print(f"\n📄 Procesando: {pdf_file}")

        try:

            # Cargar PDF
            loader = PyPDFLoader(os.path.join(PDF_FOLDER, pdf_file))
            documentos = loader.load()

            print(f"   📑 Páginas detectadas: {len(documentos)}")

            # Dividir en fragmentos
            fragmentos = text_splitter.split_documents(documentos)

            print(f"   ✂️ Fragmentos generados: {len(fragmentos)}")


            # =========================================================
            # GENERACIÓN DE EMBEDDINGS
            # =========================================================

            for i, fragmento in enumerate(
                tqdm(fragmentos, desc="   🧠 Generando embeddings")
            ):

                # Generar vector semántico
                vector = embeddings.embed_query(fragmento.page_content)

                # Metadata útil para trazabilidad
                metadata = {
                    "fuente": pdf_file,
                    "pagina": fragmento.metadata.get("page", 0) + 1,
                    "fragmento": i + 1
                }

                # Datos que se guardarán en Supabase
                data = {
                    "content": fragmento.page_content,
                    "metadata": metadata,
                    "embedding": vector
                }

                # Insertar en la tabla documents
                supabase.table("documents").insert(data).execute()

                total_chunks += 1

            print(f"   ✅ {pdf_file} procesado correctamente")

        except Exception as e:
            print(f"\n❌ Error procesando {pdf_file}: {e}")


    print(f"\n🎉 Indexación terminada. {total_chunks} fragmentos guardados.")


# =========================================================
# LIMPIAR BASE DE DATOS
# =========================================================

def limpiar_base_datos():
    """
    Elimina todos los documentos de la tabla 'documents'.
    Útil cuando quieres volver a indexar todo desde cero.
    """

    confirmar = input("¿Eliminar TODOS los documentos de Supabase? (s/N): ")

    if confirmar.lower() == "s":

        try:

            supabase.table("documents").delete().neq("id", 0).execute()

            print("🗑️ Base de datos limpiada.")

        except Exception as e:

            print(f"❌ Error al limpiar la base: {e}")


# =========================================================
# MENÚ PRINCIPAL
# =========================================================

if __name__ == "__main__":

    print("="*50)
    print("📚 INDEXADOR DE PDFs - RAG LOCAL")
    print("="*50)

    while True:

        print("\nOpciones:")
        print("1. Procesar PDFs")
        print("2. Limpiar base de datos")
        print("3. Salir")

        opcion = input("Selecciona (1-3): ")

        if opcion == "1":
            procesar_pdfs()

        elif opcion == "2":
            limpiar_base_datos()

        elif opcion == "3":
            print("👋 Saliendo...")
            break

        else:
            print("Opción no válida.")