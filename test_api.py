
import requests
import json

# URL de la API
API_URL = "http://localhost:8000/predict"

# Ejemplos de texto para probar
ejemplos = [
    "Esta película es increíble, me encantó!",
    "Que mala película, perdi mi tiempo",
    "This movie is amazing!",  #probando en ingles 
    "This is the worst movie ever",
    "Muy buena la pelicula, la disfrute mucho",
    "Terrible experiencia, no lo recomiendo",
    "I absolutely loved the storyline and the characters.", #probando en ingles 
]



for i, texto in enumerate(ejemplos, 1):
    print(f"\n{i}. Texto: '{texto}'")
    
    try:
        response = requests.post(
            API_URL,
            json={"text": texto},
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            resultado = response.json()
            print(f"original: {resultado['texto_original']}")
            print(f"ttraducido: {resultado['texto_traducido']}")
            print(f"sentimiento: {resultado['label'].upper()}")
            print(f"probabilidad: {resultado['probabilidad']:.4f}")
        else:
            print(f"   Error {response.status_code}: {response.text}")
    
    except requests.exceptions.ConnectionError:
        print("Error: No se pudo conectar al servidor")
        print("Asegúrate de que el servidor esté corriendo:")
        print("python upana_practica_lstm.py")
        break
    except Exception as e:
        print(f"Error inesperado: {e}")

print("\n" + "=" * 60)
