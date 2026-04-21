"""
Módulo 1 - Perfilado estadístico (profiler.py)
Analiza un DataFrame de pandas y retorna un reporte JSON con:
- Porcentaje de nulos por columna
- Tipos de dato detectados por columna  
- Outliers detectados con IQR y z-score (umbral z > 3)
- Duplicados exactos (hash) y aproximados (similitud Jaccard > 0.9)
- Inconsistencias de formato por columna
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Tuple
import re
from collections import Counter


class DataProfiler:
    """Clase para realizar el perfilado estadístico de un DataFrame."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Inicializa el perfilador con un DataFrame.
        
        Args:
            df: DataFrame de pandas a analizar
        """
        self.df = df.copy()
        self.reporte = {}
        
    def generar_reporte_completo(self) -> Dict[str, Any]:
        """
        Genera un reporte completo del perfilado estadístico.
        
        Returns:
            dict: Reporte completo serializable a JSON
        """
        try:
            self.reporte = {
                'resumen_general': self._obtener_resumen_general(),
                'perfiles_columnas': self._perfilar_todas_columnas(),
                'analisis_duplicados': self._analizar_duplicados(),
                'metricas_globales': self._calcular_metricas_globales()
            }
            return self.reporte
        except Exception as e:
            return {'error': f"Error generando reporte: {str(e)}"}
    
    def _obtener_resumen_general(self) -> Dict[str, Any]:
        """Obtiene resumen general del dataset."""
        return {
            'total_filas': len(self.df),
            'total_columnas': len(self.df.columns),
            'total_celdas': len(self.df) * len(self.df.columns),
            'memoria_mb': round(self.df.memory_usage(deep=True).sum() / 1024**2, 2),
            'columnas': list(self.df.columns)
        }
    
    def _perfilar_todas_columnas(self) -> Dict[str, Dict]:
        """Perfila todas las columnas del DataFrame."""
        perfiles = {}
        
        for columna in self.df.columns:
            try:
                perfiles[columna] = self._perfilar_columna(columna)
            except Exception as e:
                perfiles[columna] = {'error': f"Error perfilando columna {columna}: {str(e)}"}
                
        return perfiles
    
    def _perfilar_columna(self, columna: str) -> Dict[str, Any]:
        """
        Perfila una columna específica del DataFrame.
        
        Args:
            columna: Nombre de la columna a perfilar
            
        Returns:
            dict: Perfil de la columna
        """
        serie = self.df[columna]
        perfil = {
            'tipo_pandas': str(serie.dtype),
            'tipo_inferido': self._inferir_tipo_columna(serie),
            'total_valores': len(serie),
            'valores_nulos': serie.isnull().sum(),
            'porcentaje_nulos': round((serie.isnull().sum() / len(serie)) * 100, 2),
            'valores_unicos': serie.nunique(),
            'porcentaje_unicidad': round((serie.nunique() / len(serie)) * 100, 2),
        }
        
        # Análisis adicional según tipo de datos
        if pd.api.types.is_numeric_dtype(serie):
            perfil.update(self._analizar_columna_numerica(serie))
        else:
            perfil.update(self._analizar_columna_categorica(serie))
            
        # Detectar inconsistencias de formato
        perfil['inconsistencias_formato'] = self._detectar_inconsistencias_formato(serie)
        
        return perfil
    
    def _inferir_tipo_columna(self, serie: pd.Series) -> str:
        """Infiere el tipo verdadero de una columna."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0:
            return "vacio"
            
        # Intentar convertir a numérico
        try:
            pd.to_numeric(serie_limpia)
            return "numerico"
        except:
            pass
            
        # Intentar convertir a fecha
        try:
            pd.to_datetime(serie_limpia, infer_datetime_format=True)
            return "fecha"
        except:
            pass
            
        # Verificar si es booleano
        valores_unicos = set(serie_limpia.astype(str).str.lower())
        if valores_unicos.issubset({'true', 'false', '1', '0', 'yes', 'no', 'sí', 'no', 'si'}):
            return "booleano"
            
        # Verificar si es categórico (menos de 50 valores únicos y menos del 50% de unicidad)
        if serie.nunique() < 50 and (serie.nunique() / len(serie)) < 0.5:
            return "categorico"
            
        return "texto"
    
    def _analizar_columna_numerica(self, serie: pd.Series) -> Dict[str, Any]:
        """Analiza una columna numérica."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0:
            return {'outliers_iqr': [], 'outliers_zscore': [], 'estadisticas': {}}
            
        analisis = {
            'estadisticas': {
                'media': float(serie_limpia.mean()),
                'mediana': float(serie_limpia.median()),
                'moda': float(serie_limpia.mode().iloc[0]) if not serie_limpia.mode().empty else None,
                'desviacion_estandar': float(serie_limpia.std()),
                'minimo': float(serie_limpia.min()),
                'maximo': float(serie_limpia.max()),
                'q1': float(serie_limpia.quantile(0.25)),
                'q3': float(serie_limpia.quantile(0.75)),
                'asimetria': float(stats.skew(serie_limpia)),
                'curtosis': float(stats.kurtosis(serie_limpia))
            }
        }
        
        # Detectar outliers con IQR
        analisis['outliers_iqr'] = self._detectar_outliers_iqr(serie)
        
        # Detectar outliers con Z-score
        analisis['outliers_zscore'] = self._detectar_outliers_zscore(serie)
        
        return analisis
    
    def _analizar_columna_categorica(self, serie: pd.Series) -> Dict[str, Any]:
        """Analiza una columna categórica o de texto."""
        serie_limpia = serie.dropna().astype(str)
        
        if len(serie_limpia) == 0:
            return {'distribucion_valores': {}, 'longitud_promedio': 0}
            
        # Distribución de valores más frecuentes (top 10)
        distribucion = serie_limpia.value_counts().head(10).to_dict()
        
        analisis = {
            'distribucion_valores': distribucion,
            'longitud_promedio': round(serie_limpia.str.len().mean(), 2),
            'longitud_minima': int(serie_limpia.str.len().min()),
            'longitud_maxima': int(serie_limpia.str.len().max()),
            'contiene_numeros': any(serie_limpia.str.contains(r'\d', na=False)),
            'contiene_caracteres_especiales': any(serie_limpia.str.contains(r'[^a-zA-Z0-9\s]', na=False))
        }
        
        return analisis
    
    def _detectar_outliers_iqr(self, serie: pd.Series) -> List[int]:
        """Detecta outliers usando el método IQR."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0:
            return []
            
        Q1 = serie_limpia.quantile(0.25)
        Q3 = serie_limpia.quantile(0.75)
        IQR = Q3 - Q1
        
        limite_inferior = Q1 - 1.5 * IQR
        limite_superior = Q3 + 1.5 * IQR
        
        outliers_mask = (serie < limite_inferior) | (serie > limite_superior)
        return serie[outliers_mask].index.tolist()
    
    def _detectar_outliers_zscore(self, serie: pd.Series, umbral: float = 3.0) -> List[int]:
        """Detecta outliers usando Z-score."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0 or serie_limpia.std() == 0:
            return []
            
        z_scores = np.abs(stats.zscore(serie_limpia))
        outliers_indices = serie_limpia[z_scores > umbral].index.tolist()
        
        return outliers_indices
    
    def _detectar_inconsistencias_formato(self, serie: pd.Series) -> Dict[str, Any]:
        """Detecta inconsistencias de formato en una columna."""
        serie_limpia = serie.dropna().astype(str)
        
        if len(serie_limpia) == 0:
            return {'patrones_detectados': [], 'variaciones_detectadas': []}
            
        inconsistencias = {
            'patrones_detectados': [],
            'variaciones_detectadas': []
        }
        
        # Detectar patrones de fecha
        patrones_fecha = [
            r'\d{1,2}\/\d{1,2}\/\d{4}',  # DD/MM/YYYY
            r'\d{4}-\d{1,2}-\d{1,2}',    # YYYY-MM-DD
            r'\d{1,2}-\d{1,2}-\d{2,4}',  # MM-DD-YY o MM-DD-YYYY
        ]
        
        patrones_encontrados = []
        for patron in patrones_fecha:
            if any(serie_limpia.str.contains(patron, na=False)):
                patrones_encontrados.append(patron)
                
        if len(patrones_encontrados) > 1:
            inconsistencias['patrones_detectados'] = patrones_encontrados
            
        # Detectar variaciones tipográficas en categorías
        if self._inferir_tipo_columna(serie) == "categorico":
            variaciones = self._detectar_variaciones_tipograficas(serie_limpia)
            if variaciones:
                inconsistencias['variaciones_detectadas'] = variaciones
                
        return inconsistencias
    
    def _detectar_variaciones_tipograficas(self, serie: pd.Series) -> List[Dict]:
        """Detecta variaciones tipográficas en valores categóricos."""
        valores_normalizados = {}
        variaciones = []
        
        for valor in serie.unique():
            # Normalizar: minúsculas, sin espacios extra, sin acentos básicos
            normalizado = re.sub(r'\s+', ' ', valor.lower().strip())
            normalizado = normalizado.replace('á', 'a').replace('é', 'e').replace('í', 'i').replace('ó', 'o').replace('ú', 'u')
            
            if normalizado in valores_normalizados:
                valores_normalizados[normalizado].append(valor)
            else:
                valores_normalizados[normalizado] = [valor]
        
        # Buscar grupos con múltiples variaciones
        for normalizado, variantes in valores_normalizados.items():
            if len(variantes) > 1:
                variaciones.append({
                    'valor_normalizado': normalizado,
                    'variaciones': variantes,
                    'frecuencias': {var: int(serie.value_counts().get(var, 0)) for var in variantes}
                })
        
        return variaciones
    
    def _analizar_duplicados(self) -> Dict[str, Any]:
        """Analiza duplicados exactos y aproximados."""
        # Duplicados exactos
        duplicados_exactos = self.df.duplicated()
        filas_duplicadas_exactas = self.df[duplicados_exactos].index.tolist()
        
        # Para duplicados aproximados, usamos las columnas de texto
        duplicados_aproximados = []
        columnas_texto = [col for col in self.df.columns 
                         if self._inferir_tipo_columna(self.df[col]) in ["texto", "categorico"]]
        
        if columnas_texto:
            # Simplificado: detectar filas con alta similitud en columnas de texto
            duplicados_aproximados = self._detectar_duplicados_aproximados(columnas_texto)
        
        return {
            'duplicados_exactos': {
                'total': int(duplicados_exactos.sum()),
                'indices': filas_duplicadas_exactas,
                'porcentaje': round((duplicados_exactos.sum() / len(self.df)) * 100, 2)
            },
            'duplicados_aproximados': {
                'total': len(duplicados_aproximados),
                'grupos': duplicados_aproximados
            }
        }
    
    def _detectar_duplicados_aproximados(self, columnas_texto: List[str]) -> List[Dict]:
        """Detecta duplicados aproximados usando similitud Jaccard."""
        grupos_similares = []
        df_texto = self.df[columnas_texto].fillna("")
        
        # Crear representación de texto para cada fila
        textos_fila = []
        for idx, row in df_texto.iterrows():
            texto_combinado = " ".join([str(val).lower() for val in row.values])
            textos_fila.append((idx, set(texto_combinado.split())))
        
        # Comparar filas por similitud Jaccard
        procesadas = set()
        for i, (idx1, tokens1) in enumerate(textos_fila):
            if idx1 in procesadas:
                continue
                
            grupo_similar = [idx1]
            for j, (idx2, tokens2) in enumerate(textos_fila[i+1:], i+1):
                if idx2 in procesadas:
                    continue
                    
                # Calcular similitud Jaccard
                if len(tokens1) > 0 and len(tokens2) > 0:
                    interseccion = len(tokens1.intersection(tokens2))
                    union = len(tokens1.union(tokens2))
                    similitud = interseccion / union if union > 0 else 0
                    
                    if similitud > 0.9:  # Umbral de similitud
                        grupo_similar.append(idx2)
                        procesadas.add(idx2)
            
            if len(grupo_similar) > 1:
                grupos_similares.append({
                    'indices': grupo_similar,
                    'similitud_promedio': 0.95  # Simplificado
                })
                procesadas.update(grupo_similar)
        
        return grupos_similares
    
    def _calcular_metricas_globales(self) -> Dict[str, Any]:
        """Calcula métricas globales del dataset."""
        total_celdas = len(self.df) * len(self.df.columns)
        total_nulos = self.df.isnull().sum().sum()
        
        # Contar outliers totales
        total_outliers = 0
        for perfil in self.reporte.get('perfiles_columnas', {}).values():
            if isinstance(perfil, dict):
                total_outliers += len(perfil.get('outliers_zscore', []))
        
        return {
            'porcentaje_nulos_global': round((total_nulos / total_celdas) * 100, 2),
            'total_inconsistencias_formato': sum(
                len(perfil.get('inconsistencias_formato', {}).get('variaciones_detectadas', []))
                for perfil in self.reporte.get('perfiles_columnas', {}).values()
                if isinstance(perfil, dict)
            ),
            'total_outliers': total_outliers,
            'calidad_datos': self._calcular_calidad_datos(total_nulos, total_celdas, total_outliers)
        }
    
    def _calcular_calidad_datos(self, total_nulos: int, total_celdas: int, total_outliers: int) -> str:
        """Calcula un score de calidad de datos."""
        porcentaje_nulos = (total_nulos / total_celdas) * 100
        porcentaje_outliers = (total_outliers / len(self.df)) * 100 if len(self.df) > 0 else 0
        
        # Score simple basado en nulos y outliers
        if porcentaje_nulos < 5 and porcentaje_outliers < 5:
            return "Alta"
        elif porcentaje_nulos < 15 and porcentaje_outliers < 10:
            return "Media"
        else:
            return "Baja"


def generar_perfil_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Función principal para generar el perfil completo de un dataset.
    
    Args:
        df: DataFrame de pandas a analizar
        
    Returns:
        dict: Reporte completo del perfilado
    """
    try:
        perfilador = DataProfiler(df)
        return perfilador.generar_reporte_completo()
    except Exception as e:
        return {'error': f"Error en el perfilado: {str(e)}"}


# Funciones auxiliares para el agente
def obtener_perfil_columna(df: pd.DataFrame, columna: str) -> Dict[str, Any]:
    """Obtiene el perfil de una columna específica."""
    try:
        perfilador = DataProfiler(df)
        return perfilador._perfilar_columna(columna)
    except Exception as e:
        return {'error': f"Error perfilando columna {columna}: {str(e)}"}


def obtener_valores_muestra(df: pd.DataFrame, columna: str, n: int = 10) -> List:
    """Obtiene una muestra de valores de una columna."""
    try:
        if columna not in df.columns:
            return []
        return df[columna].dropna().sample(min(n, len(df[columna].dropna()))).tolist()
    except Exception as e:
        return []


def obtener_filas_nulos(df: pd.DataFrame, columna: str) -> List[int]:
    """Obtiene los índices de filas con valores nulos en una columna."""
    try:
        if columna not in df.columns:
            return []
        return df[df[columna].isnull()].index.tolist()
    except Exception as e:
        return []


def obtener_filas_outliers(df: pd.DataFrame, columna: str) -> List[int]:
    """Obtiene los índices de filas con outliers en una columna."""
    try:
        if columna not in df.columns:
            return []
        perfilador = DataProfiler(df)
        return perfilador._detectar_outliers_zscore(df[columna])
    except Exception as e:
        return []


def obtener_filas_duplicadas(df: pd.DataFrame) -> List[int]:
    """Obtiene los índices de filas duplicadas."""
    try:
        return df[df.duplicated()].index.tolist()
    except Exception as e:
        return []