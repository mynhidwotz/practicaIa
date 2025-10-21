# Proyecto LSTM - UPANA

## Descripción

API de análisis de sentimientos usando LSTM entrenada con el dataset IMDB.
El sistema puede analizar textos en español e inglés.

## Requisitos

- Python 3.12 o superior

## Pasos para ejecutar

### 1. Crear el entorno virtual

```powershell
py -m venv venv
```

### 2. Activar el entorno virtual

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Instalar las dependencias

```powershell
pip install -r requirements.txt
```

### 4. Entrenar el modelo

```powershell
python train_model.py
```

Este proceso toma algunos minutos y crea los archivos en `models/`

### 5. Iniciar el servidor

```powershell
python upana_practica_lstm.py
```

El servidor estará en `http://localhost:8000`

### 6. Probar la API

En otra terminal (con el entorno activado):

```powershell
.\venv\Scripts\Activate.ps1
python test_api.py
```

O usar curl:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Esta película es increíble\"}"
```

## Desactivar el entorno

```powershell
deactivate
```

- Asegúrate de activar el entorno virtual antes de trabajar
- Para actualizar dependencias, modifica `requirements.txt` y ejecuta `pip install -r requirements.txt`
