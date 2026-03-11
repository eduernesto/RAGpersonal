¡Claro! Aquí tienes el resumen ejecutivo de tu proyecto RAG Local, directo al grano para que cualquiera entienda el poder de lo que has montado.

🤖 ¿Qué es?
Es un sistema de Generación Aumentada por Recuperación (RAG). Básicamente, le das "memoria" a una Inteligencia Artificial (Llama 3.2) utilizando tus propios documentos (PDFs), permitiendo que responda preguntas basadas en información real y privada que no estaba en su entrenamiento original.

🛠️ ¿Qué hace?
Indexación: Lee tus PDFs, los corta en fragmentos y los convierte en vectores numéricos (embeddings) usando el modelo nomic-embed-text.

Almacenamiento: Guarda esos vectores en una base de datos Supabase (PostgreSQL con pgvector).

Recuperación: Cuando haces una pregunta, busca los fragmentos más parecidos en la base de datos.

Respuesta: Le entrega esos fragmentos a Llama 3.2 (corriendo en Docker) para que redacte una respuesta precisa basada únicamente en tus archivos.

🚀 ¿Cómo usarlo?
1. Preparación
Asegúrate de que Ollama esté corriendo en Docker.

Ten tus credenciales listas en el archivo .env dentro de la carpeta scripts.

Coloca tus archivos (como tu CV) en la carpeta data.

2. Carga de datos
Ejecuta el indexador para subir la información a la nube:

PowerShell
python scripts/indexar.py
Selecciona la opción 1 para procesar los PDFs.

3. Consulta
Inicia el chat para interactuar con tus documentos:

PowerShell
python scripts/consultar.py
¡Pregúntale lo que quieras! Por ejemplo: "¿Cuáles son las habilidades principales de Eduardo?".
