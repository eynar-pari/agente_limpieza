# 🤖 Agente Inteligente de Limpieza de Datos

Prototipo funcional de un agente inteligente para detección y corrección automatizada de errores en datos tabulares CSV usando el paradigma ReAct con LangChain y Claude API.

## 📋 Descripción

Este proyecto implementa un agente inteligente que:
- ✅ Analiza datasets CSV y detecta errores automáticamente
- 🔧 Propone correcciones específicas usando técnicas de ML
- 🤖 Utiliza el paradigma ReAct con Claude 3 Sonnet para razonamiento
- 📊 Genera reportes detallados de explicabilidad
- 💻 Proporciona una interfaz web interactiva con Streamlit

## 🏗️ Stack Tecnológico

- **Python 3.11+**
- **LangChain** - Framework para agentes ReAct
- **Anthropic Claude API** - Modelo claude-sonnet-4-6
- **Streamlit** - Interfaz web interactiva
- **pandas + numpy + scipy** - Análisis estadístico
- **python-dotenv** - Manejo de variables de entorno

## 📁 Estructura del Proyecto

```
agente_limpieza/
├── app.py                    # Aplicación principal Streamlit
├── modules/
│   ├── __init__.py
│   ├── profiler.py          # Módulo 1: Perfilado estadístico
│   ├── agent.py             # Módulo 2: Agente ReAct + Claude
│   ├── corrector.py         # Módulo 3: Motor de correcciones
│   └── explainer.py         # Módulo 4: Reportes de explicabilidad
├── generate_test_data.py     # Generador de datos de prueba
├── requirements.txt          # Dependencias del proyecto
├── .env.example             # Plantilla para variables de entorno
└── README.md               # Este archivo
```

## 🚀 Instalación y Configuración

### 1. Clonar o Descargar el Proyecto

```bash
# Si tienes el código en un repositorio
git clone <url-repositorio>
cd agente_limpieza

# O simplemente navega al directorio si descargaste los archivos
cd agente_limpieza
```

### 2. Crear Entorno Virtual (Recomendado)

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
# En Windows:
venv\\Scripts\\activate
# En Linux/Mac:
source venv/bin/activate
```

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar API Key de Anthropic

1. Copia el archivo de ejemplo:
```bash
cp .env.example .env
```

2. Edita el archivo `.env` y agrega tu API key:
```bash
ANTHROPIC_API_KEY=tu_api_key_de_anthropic_aqui
```

> **📝 Nota:** Puedes obtener tu API key desde [console.anthropic.com](https://console.anthropic.com). También puedes ingresar la API key directamente en la interfaz web.

## 🎯 Uso del Sistema

### 1. Generar Datos de Prueba (Opcional)

```bash
python generate_test_data.py
```

Este comando genera un archivo `datos_prueba_ine.csv` con 500 filas simulando datos de encuesta con errores introducidos intencionalmente:
- ❌ 50+ valores nulos distribuidos
- 🔄 30 duplicados exactos  
- 📝 40+ inconsistencias de formato
- ⚠️ 20+ outliers extremos
- 🔢 Errores de tipos de datos

### 2. Ejecutar la Aplicación

```bash
streamlit run app.py
```

### 3. Usar la Interfaz Web

1. **📁 Subir Archivo CSV**: Usa el sidebar para cargar tu archivo
2. **🔑 API Key**: Ingresa tu API key de Anthropic
3. **🚀 Analizar**: Presiona el botón para iniciar el análisis
4. **📊 Navegar por Tabs**:
   - **Perfil del Dataset**: Visualiza métricas y estadísticas
   - **Detección de Errores**: Ve los errores encontrados por el agente
   - **Corrección**: Selecciona y aplica correcciones
   - **Reporte**: Descarga reportes en JSON/Markdown

## 🔧 Tipos de Errores Detectados

### 1. 🔴 Valores Nulos
- **Detección**: Porcentaje de nulos por columna
- **Corrección**: 
  - Categóricos: Imputación con moda
  - Numéricos simétricos: Imputación con media
  - Numéricos asimétricos: Imputación with mediana

### 2. 🔄 Duplicados
- **Detección**: Registros idénticos o similares (Jaccard > 0.9)
- **Corrección**: Eliminar conservando registro con menos nulos

### 3. 📝 Inconsistencias de Formato
- **Detección**: 
  - Fechas en múltiples formatos
  - Variaciones tipográficas en categorías
- **Corrección**: Normalización al formato más frecuente

### 4. 🔢 Errores de Tipo de Dato
- **Detección**: Valores almacenados en tipos incorrectos
- **Corrección**: Conversión forzada al tipo inferido

### 5. ⚠️ Outliers
- **Detección**: IQR y Z-score (umbral > 3)
- **Corrección**: Marcar con flag sin eliminar datos

## 🤖 Cómo Funciona el Agente ReAct

### Paradigma ReAct (Reasoning + Acting)
El agente sigue este patrón iterativo:

1. **🤔 Thought**: Analiza el problema y planifica
2. **🔧 Action**: Usa herramientas específicas para investigar
3. **💡 Observation**: Evalúa los resultados
4. **🔄 Repeat**: Itera hasta completar el análisis

### Herramientas Disponibles
- `get_column_profile()`: Perfil estadístico completo de columnas
- `get_sample_values()`: Muestra de valores para inspección
- `get_null_rows()`: Índices de filas con nulos
- `get_outlier_rows()`: Índices de filas con outliers  
- `get_duplicate_rows()`: Índices de duplicados
- `get_dataset_overview()`: Visión general del dataset

## 📊 Reportes de Explicabilidad

### Contenido de Reportes
- 🎯 **Resumen Ejecutivo**: Estadísticas generales
- 🔧 **Detalle de Correcciones**: Qué se hizo y por qué
- 📈 **Métricas de Impacto**: % celdas afectadas, tiempo procesamiento
- 💡 **Recomendaciones**: Mejores prácticas para el futuro

### Formatos de Exportación
- **JSON**: Para integración con otros sistemas
- **Markdown**: Listo para documentación/monografías

## 🧪 Ejemplo de Flujo Completo

```python
# 1. Generar datos de prueba
python generate_test_data.py

# 2. Iniciar aplicación
streamlit run app.py

# 3. En la interfaz web:
#    - Subir datos_prueba_ine.csv  
#    - Ingresar API key
#    - Analizar dataset
#    - Revisar errores detectados
#    - Seleccionar correcciones
#    - Aplicar correcciones
#    - Descargar resultados y reportes
```

## 🔧 Personalización y Extensión

### Agregar Nuevos Tipos de Error
1. Extiende la clase `DataProfiler` en `profiler.py`
2. Añade nuevas herramientas en `agent.py`
3. Implementa correcciones en `corrector.py`

### Modificar Estrategias de Corrección
Edita las funciones de corrección específicas en `corrector.py`:
- `_corregir_nulos()`
- `_corregir_duplicados()`
- `_corregir_formato()`
- etc.

### Personalizar Prompts del Agente
Modifica el método `_crear_prompt_analisis()` en `agent.py`

## 📝 Requisitos del Sistema

- **Python**: 3.11 o superior
- **RAM**: Mínimo 4GB, recomendado 8GB
- **API Key**: Anthropic Claude con créditos disponibles
- **Conexión**: Internet para llamadas a la API

## ⚠️ Limitaciones y Consideraciones

### Limitaciones Técnicas
- **Tamaño de Dataset**: Optimizado para datasets hasta 10k filas
- **Rate Limits**: Respeta los límites de la API de Anthropic
- **Idioma**: Interfaz y mensajes en español

### Consideraciones de Privacidad
- Los datos se envían a la API de Anthropic para análisis
- No se almacenan datos permanentemente
- Revisar términos de servicio de Anthropic para uso empresarial

## 🐛 Solución de Problemas

### Error: "API key inválida"
- Verifica que la API key sea correcta
- Confirma que tengas créditos disponibles en tu cuenta

### Error: "Timeout de agente"  
- Dataset muy grande, considera reducir el tamaño
- Verifica conexión a internet

### Error: "Correcciones no aplicadas"
- Revisa logs en la interfaz para detalles específicos
- Algunos errores pueden requerir intervención manual

## 🤝 Contribuciones

Este es un prototipo educativo/investigativo. Para contribuir:

1. Fork del proyecto
2. Crear branch para nueva funcionalidad
3. Implementar mejoras con tests
4. Crear pull request con descripción detallada

## 📜 Licencia

Este proyecto es de uso académico/educativo. Ver licencia específica para uso comercial.

## 👨‍💻 Autor

Desarrollado como prototipo de investigación en IA aplicada a calidad de datos.

---

## 📞 Soporte

Para preguntas o problemas:
- 📧 Crear issue en el repositorio
- 📖 Revisar documentación de [LangChain](https://docs.langchain.com/)
- 🤖 Consultar docs de [Anthropic](https://docs.anthropic.com/)

---

**⚡ ¡Empieza a limpiar tus datos con IA ahora mismo!**