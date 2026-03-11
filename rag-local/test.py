# test_install_final.py
import sys
import requests
from langchain_ollama import OllamaEmbeddings

print("="*50)
print("🔧 VERIFICACIÓN FINAL - OLLAMA EN DOCKER")
print("="*50)

# 1. Verificar que el contenedor está respondiendo
print("\n🌐 Paso 1: Probando API directa de Ollama...")
try:
    response = requests.get("http://localhost:11434/api/tags", timeout=5)
    print(f"✅ API respondió en localhost:11434")
    print(f"   Modelos: {[m['name'] for m in response.json().get('models', [])]}")
except Exception as e:
    print(f"❌ Error: {e}")

# 2. Probar host.docker.internal
print("\n🌐 Paso 2: Probando host.docker.internal...")
try:
    response = requests.get("http://host.docker.internal:11434/api/tags", timeout=5)
    print(f"✅ API respondió en host.docker.internal:11434")
    print(f"   Modelos: {[m['name'] for m in response.json().get('models', [])]}")
except Exception as e:
    print(f"❌ Error: {e}")

# 3. Probar LangChain con la URL correcta
print("\n🧠 Paso 3: Probando LangChain + OllamaEmbeddings...")
try:
    # Esta es la URL que DEBE funcionar para Windows + Docker
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://host.docker.internal:11434"  # ✅ URL correcta
    )
    
    print("   Generando embedding...")
    test_vector = embeddings.embed_query("Hola mundo")
    print(f"✅ ¡Éxito! Vector de {len(test_vector)} dimensiones generado")
    print(f"   Primos 3 valores: {test_vector[:3]}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\n💡 Si falla, prueba con localhost:")
    try:
        embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url="http://localhost:11434"  # Alternativa
        )
        test_vector = embeddings.embed_query("Hola mundo")
        print(f"✅ ¡Funcionó con localhost! Vector de {len(test_vector)} dimensiones")
    except Exception as e2:
        print(f"❌ También falló con localhost: {e2}")

print("\n" + "="*50)
print("✅ VERIFICACIÓN COMPLETADA")
print("="*50)