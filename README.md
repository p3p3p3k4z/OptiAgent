# OptiAgent-RAG: Sistema Multiagente Inteligente para Investigación en Óptica

OptiAgent-RAG es una aplicación de Inteligencia Artificial especializada en óptica. Orquesta un flujo multiagente que procesa documentación en PDFs locales y consultas a la web en tiempo real, cruzando la información para generar reportes técnicos de alto rigor académico.

## ✨ Características y Capacidades (Novedades)
- **Arquitectura Modular RAG:** Usa `FAISS` en memoria y *Semantic Chunking* (división semántica de texto) para extraer la información más relevante de tus documentos PDF de manera precisa.
- **Arsenal Científico Completo:** Integración nativa con herramientas como `arXiv`, `PubMed` y `Wikipedia` para dotar al agente de conocimiento teórico profundo.
- **Scraping Profundo (Anti-Evasión):** Cuenta con un "navegador fantasma" basado en **Selenium y BeautifulSoup** que le permite al agente evadir bloqueos 403 de servidores web y extraer contenido directo cuando el resumen de búsqueda general es insuficiente.
- **Memoria Persistente:** Usa `MemorySaver` de LangGraph acoplado al ID de sesión de Streamlit para recordar todo el contexto de la conversación (historial de chat real).
- **Flexibilidad Multi-Modelo:** Preparado para ejecutar flujos de razonamiento usando los mejores modelos disponibles en **Google Gemini**, **Groq** o **Cohere** mediante un selector dinámico en la interfaz.
- **Exportación SMTP:** Incluye la capacidad de enviar el reporte final limpiamente maquetado a cualquier dirección de correo electrónico real utilizando un módulo de notificaciones nativo en Python.

## 🏗️ Arquitectura de Agentes

El sistema opera mediante cuatro agentes orquestados con **LangGraph**:

1. **Agente A (Analizador PDF):** Ejecuta RAG sobre los documentos físicos extrayendo el contexto local.
2. **Agente B (Búsqueda Web Científica):** Genera múltiples consultas académicas, utiliza el arsenal de herramientas teóricas y levanta el scraper profundo de Selenium si lo considera necesario.
3. **Agente C (Fusionador):** Evalúa el contexto local vs. el contexto web, detecta convergencias o contradicciones, y genera una síntesis unificada.
4. **Agente D (Redactor Experto):** Escribe el reporte final en Markdown, estructurando el conocimiento en español técnico y citando directamente las fuentes utilizadas.

## 🚀 Guía de Instalación y Ejecución

### 1. Clonar y preparar entorno
```bash
# Entrar al directorio
cd OptiAgent

# Crear un ENTORNO VIRTUAL LIMPIO (Recomendado para evitar conflictos de dependencias)
python -m venv venv
source venv/bin/activate  # En Linux/Mac
# venv\Scripts\activate   # En Windows

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Configurar Variables de Entorno
Copia el archivo de ejemplo (o crea un `.env`) y agrega tus credenciales:
```env
GEMINI_API_KEY="tu_clave_de_gemini"
TAVILY_API_KEY="tu_clave_de_tavily"
GROQ_API_KEY="tu_clave_de_groq"
COHERE_API_KEY="tu_clave_de_cohere"

# Configuración para envío de reportes
EMAIL_SENDER="tu_correo@gmail.com"
EMAIL_PASSWORD="tu_contraseña_de_aplicacion"
```

### 3. Agregar Datos (PDFs)
Asegúrate de colocar los documentos PDF que desees indexar dentro de la carpeta `data_pdf/`.

### 4. Ejecutar la Aplicación
Lanza la interfaz web usando Streamlit:
```bash
streamlit run App.py
```
Abre tu navegador en la URL indicada (generalmente `http://localhost:8501`).

## 💡 Ejemplos Prácticos de Preguntas

Puedes probar el sistema con estas consultas de diferente nivel de complejidad:

1. **Básico:** "¿Qué es la aberración esférica y cómo se corrige en los telescopios?"
2. **Intermedio:** "Explica el funcionamiento y los beneficios de usar el interferómetro de Twyman-Green frente al interferómetro de Fizeau."
3. **Avanzado:** "Genera un informe sobre los métodos matemáticos y físicos aplicados en el Optical Shop Testing para medir superficies asféricas, citando las teorías base."

## ☁️ Despliegue en la Nube
*Sección reservada para la Fase 4: Despliegue (Streamlit Community Cloud u OCI Compute).*
