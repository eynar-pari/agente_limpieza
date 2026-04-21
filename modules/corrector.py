"""
Módulo 3 - Corrector (corrector.py)
Aplica correcciones automáticas basadas en los errores detectados por el agente.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from datetime import datetime
import re
from scipy import stats

from .agent import ErrorReport


class CorrectoresDatos:
    """Clase para aplicar correcciones automáticas a un DataFrame."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Inicializa el corrector con un DataFrame.
        
        Args:
            df: DataFrame original a corregir
        """
        self.df_original = df.copy()
        self.df_corregido = df.copy()
        self.log_operaciones = []
        self.estadisticas_correccion = {}
        
    def aplicar_correcciones(self, correcciones: List[ErrorReport]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """
        Aplica todas las correcciones especificadas al DataFrame.
        
        Args:
            correcciones: Lista de ErrorReport con las correcciones a aplicar
            
        Returns:
            Tuple[pd.DataFrame, List[Dict]]: DataFrame corregido y log de operaciones
        """
        print(f"🛠️ Iniciando corrección de {len(correcciones)} errores detectados...")
        
        # Ordenar correcciones por prioridad (duplicados primero, luego otros)
        correcciones_ordenadas = self._ordenar_correcciones(correcciones)
        
        for i, correccion in enumerate(correcciones_ordenadas, 1):
            try:
                print(f"[{i}/{len(correcciones_ordenadas)}] Aplicando corrección: {correccion.tipo_error} en {correccion.columna}")
                self._aplicar_correccion_individual(correccion)
            except Exception as e:
                self._registrar_error_correccion(correccion, str(e))
        
        # Calcular estadísticas finales
        self._calcular_estadisticas_finales()
        
        print(f"✅ Corrección completada. Ver log para detalles.")
        return self.df_corregido, self.log_operaciones
    
    def _ordenar_correcciones(self, correcciones: List[ErrorReport]) -> List[ErrorReport]:
        """Ordena las correcciones por prioridad de aplicación."""
        prioridades = {
            'duplicado': 1,      # Primero eliminar duplicados
            'tipo_dato': 2,      # Luego corregir tipos
            'formato': 3,        # Después normalizar formatos
            'nulo': 4,           # Luego imputar nulos
            'outlier': 5         # Finalmente marcar outliers
        }
        
        return sorted(correcciones, key=lambda x: prioridades.get(x.tipo_error, 99))
    
    def _aplicar_correccion_individual(self, correccion: ErrorReport):
        """Aplica una corrección individual según su tipo."""
        tipo = correccion.tipo_error.lower()
        
        if tipo == 'nulo':
            self._corregir_nulos(correccion)
        elif tipo == 'duplicado':
            self._corregir_duplicados(correccion)
        elif tipo == 'formato':
            self._corregir_formato(correccion)
        elif tipo == 'tipo_dato':
            self._corregir_tipo_dato(correccion)
        elif tipo == 'outlier':
            self._marcar_outliers(correccion)
        else:
            self._registrar_operacion(
                'error',
                correccion.columna,
                f"Tipo de error no reconocido: {tipo}",
                0
            )
    
    def _corregir_nulos(self, correccion: ErrorReport):
        """Corrige valores nulos usando diferentes estrategias de imputación."""
        columna = correccion.columna
        
        if columna not in self.df_corregido.columns:
            self._registrar_error_correccion(correccion, f"Columna {columna} no existe")
            return
        
        serie_original = self.df_corregido[columna]
        nulos_antes = serie_original.isnull().sum()
        
        if nulos_antes == 0:
            self._registrar_operacion('info', columna, "No hay nulos para corregir", 0)
            return
        
        try:
            # Determinar estrategia de imputación basada en el tipo de datos
            if pd.api.types.is_numeric_dtype(serie_original):
                valor_imputacion = self._calcular_imputacion_numerica(serie_original)
                estrategia = "mediana" if self._es_distribucion_asimetrica(serie_original) else "media"
            else:
                valor_imputacion = self._calcular_imputacion_categorica(serie_original)
                estrategia = "moda"
            
            # Aplicar imputación
            self.df_corregido[columna] = serie_original.fillna(valor_imputacion)
            nulos_despues = self.df_corregido[columna].isnull().sum()
            
            self._registrar_operacion(
                'imputacion_nulos',
                columna,
                f"Imputación por {estrategia} (valor: {valor_imputacion})",
                nulos_antes - nulos_despues
            )
            
        except Exception as e:
            self._registrar_error_correccion(correccion, f"Error en imputación: {str(e)}")
    
    def _calcular_imputacion_numerica(self, serie: pd.Series) -> float:
        """Calcula el valor de imputación para columnas numéricas."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0:
            return 0
        
        # Usar mediana si la distribución es asimétrica, sino media
        if self._es_distribucion_asimetrica(serie_limpia):
            return serie_limpia.median()
        else:
            return serie_limpia.mean()
    
    def _es_distribucion_asimetrica(self, serie: pd.Series, umbral: float = 0.5) -> bool:
        """Determina si una distribución es asimétrica."""
        try:
            serie_limpia = serie.dropna()
            if len(serie_limpia) < 3:
                return False
            asimetria = abs(stats.skew(serie_limpia))
            return asimetria > umbral
        except:
            return False
    
    def _calcular_imputacion_categorica(self, serie: pd.Series) -> Any:
        """Calcula el valor de imputación para columnas categóricas."""
        serie_limpia = serie.dropna()
        
        if len(serie_limpia) == 0:
            return "DESCONOCIDO"
        
        # Usar la moda (valor más frecuente)
        moda = serie_limpia.mode()
        return moda.iloc[0] if not moda.empty else "DESCONOCIDO"
    
    def _corregir_duplicados(self, correccion: ErrorReport):
        """Elimina registros duplicados conservando el que tiene menos nulos."""
        if not correccion.filas_afectadas:
            self._registrar_operacion('info', 'todo_el_registro', "No hay duplicados para eliminar", 0)
            return
        
        try:
            filas_antes = len(self.df_corregido)
            
            # Estrategia: conservar el registro con menos nulos por grupo de duplicados
            # Primero identificar grupos de duplicados
            grupos_duplicados = self._identificar_grupos_duplicados()
            
            indices_a_eliminar = []
            
            for grupo in grupos_duplicados:
                if len(grupo) > 1:
                    # Para cada grupo, calcular nulos por fila
                    nulos_por_fila = {}
                    for idx in grupo:
                        nulos_por_fila[idx] = self.df_corregido.iloc[idx].isnull().sum()
                    
                    # Conservar la fila con menos nulos
                    fila_a_conservar = min(nulos_por_fila, key=nulos_por_fila.get)
                    
                    # Marcar las demás para eliminación
                    for idx in grupo:
                        if idx != fila_a_conservar:
                            indices_a_eliminar.append(idx)
            
            # Eliminar duplicados
            if indices_a_eliminar:
                self.df_corregido = self.df_corregido.drop(indices_a_eliminar).reset_index(drop=True)
            
            filas_eliminadas = filas_antes - len(self.df_corregido)
            
            self._registrar_operacion(
                'eliminacion_duplicados',
                'todo_el_registro',
                f"Eliminación de duplicados conservando registros con menos nulos",
                filas_eliminadas
            )
            
        except Exception as e:
            self._registrar_error_correccion(correccion, f"Error eliminando duplicados: {str(e)}")
    
    def _identificar_grupos_duplicados(self) -> List[List[int]]:
        """Identifica grupos de filas duplicadas."""
        grupos = []
        duplicados_mask = self.df_corregido.duplicated(keep=False)
        
        if not duplicados_mask.any():
            return grupos
        
        # Obtener filas duplicadas
        df_duplicados = self.df_corregido[duplicados_mask]
        
        # Agrupar por contenido
        grupos_dict = {}
        for idx in df_duplicados.index:
            # Crear hash de la fila
            fila_str = str(tuple(self.df_corregido.iloc[idx].values))
            if fila_str not in grupos_dict:
                grupos_dict[fila_str] = []
            grupos_dict[fila_str].append(idx)
        
        return list(grupos_dict.values())
    
    def _corregir_formato(self, correccion: ErrorReport):
        """Corrige inconsistencias de formato en una columna."""
        columna = correccion.columna
        
        if columna not in self.df_corregido.columns:
            self._registrar_error_correccion(correccion, f"Columna {columna} no existe")
            return
        
        try:
            serie_original = self.df_corregido[columna].copy()
            correcciones_aplicadas = 0
            
            # Detectar tipo de inconsistencia y aplicar corrección
            if self._detectar_inconsistencias_fecha(serie_original):
                self.df_corregido[columna], correcciones = self._normalizar_fechas(serie_original)
                correcciones_aplicadas = correcciones
                descripcion = "Normalización de formatos de fecha"
                
            elif self._detectar_inconsistencias_categoricas(serie_original):
                self.df_corregido[columna], correcciones = self._normalizar_categoricas(serie_original)
                correcciones_aplicadas = correcciones
                descripcion = "Normalización de categorías (minúsculas, espacios)"
                
            else:
                # Limpieza general: espacios, capitalización
                self.df_corregido[columna], correcciones = self._limpieza_general_formato(serie_original)
                correcciones_aplicadas = correcciones
                descripcion = "Limpieza general de formato"
            
            self._registrar_operacion(
                'normalizacion_formato',
                columna,
                descripcion,
                correcciones_aplicadas
            )
            
        except Exception as e:
            self._registrar_error_correccion(correccion, f"Error corrigiendo formato: {str(e)}")
    
    def _detectar_inconsistencias_fecha(self, serie: pd.Series) -> bool:
        """Detecta si una columna contiene fechas en múltiples formatos."""
        try:
            serie_str = serie.dropna().astype(str)
            if len(serie_str) == 0:
                return False
            
            patrones_fecha = [
                r'\d{1,2}\/\d{1,2}\/\d{4}',    # DD/MM/YYYY
                r'\d{4}-\d{1,2}-\d{1,2}',      # YYYY-MM-DD  
                r'\d{1,2}-\d{1,2}-\d{2,4}',    # MM-DD-YY o MM-DD-YYYY
            ]
            
            patrones_encontrados = 0
            for patron in patrones_fecha:
                if any(serie_str.str.contains(patron, na=False)):
                    patrones_encontrados += 1
            
            return patrones_encontrados > 1
            
        except:
            return False
    
    def _detectar_inconsistencias_categoricas(self, serie: pd.Series) -> bool:
        """Detecta inconsistencias en datos categóricos."""
        try:
            serie_str = serie.dropna().astype(str)
            if len(serie_str) == 0:
                return False
            
            # Buscar variaciones de capitalización o espacios
            valores_unicos = serie_str.unique()
            valores_normalizados = set()
            
            for valor in valores_unicos:
                normalizado = valor.lower().strip()
                if normalizado in valores_normalizados:
                    return True
                valores_normalizados.add(normalizado)
            
            return False
            
        except:
            return False
    
    def _normalizar_fechas(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Normaliza fechas a formato estándar YYYY-MM-DD."""
        serie_normalizada = serie.copy()
        correcciones = 0
        
        try:
            for idx in serie.index:
                if pd.notna(serie.iloc[idx]):
                    fecha_original = str(serie.iloc[idx])
                    fecha_normalizada = self._convertir_fecha_estandar(fecha_original)
                    
                    if fecha_normalizada != fecha_original:
                        serie_normalizada.iloc[idx] = fecha_normalizada
                        correcciones += 1
                        
        except Exception:
            pass
        
        return serie_normalizada, correcciones
    
    def _convertir_fecha_estandar(self, fecha_str: str) -> str:
        """Convierte una fecha a formato estándar YYYY-MM-DD."""
        try:
            # Intentar diferentes formatos
            formatos = ['%d/%m/%Y', '%Y-%m-%d', '%m-%d-%Y', '%m-%d-%y', '%d-%m-%Y']
            
            for formato in formatos:
                try:
                    fecha_obj = datetime.strptime(fecha_str, formato)
                    return fecha_obj.strftime('%Y-%m-%d')
                except ValueError:
                    continue
                    
            # Si no se puede convertir, retornar original
            return fecha_str
            
        except:
            return fecha_str
    
    def _normalizar_categoricas(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Normaliza datos categóricos."""
        serie_normalizada = serie.copy()
        correcciones = 0
        
        try:
            for idx in serie.index:
                if pd.notna(serie.iloc[idx]):
                    valor_original = str(serie.iloc[idx])
                    valor_normalizado = self._normalizar_texto(valor_original)
                    
                    if valor_normalizado != valor_original:
                        serie_normalizada.iloc[idx] = valor_normalizado
                        correcciones += 1
                        
        except Exception:
            pass
        
        return serie_normalizada, correcciones
    
    def _normalizar_texto(self, texto: str) -> str:
        """Normaliza un texto: capitalización, espacios, acentos."""
        try:
            # Limpiar espacios
            texto_limpio = re.sub(r'\s+', ' ', texto.strip())
            
            # Capitalización (primera letra mayúscula)
            texto_limpio = texto_limpio.capitalize()
            
            return texto_limpio
            
        except:
            return texto
    
    def _limpieza_general_formato(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Aplica limpieza general de formato."""
        serie_limpia = serie.copy()
        correcciones = 0
        
        try:
            for idx in serie.index:
                if pd.notna(serie.iloc[idx]):
                    valor_original = str(serie.iloc[idx])
                    valor_limpio = re.sub(r'\s+', ' ', valor_original.strip())
                    
                    if valor_limpio != valor_original:
                        serie_limpia.iloc[idx] = valor_limpio
                        correcciones += 1
                        
        except Exception:
            pass
        
        return serie_limpia, correcciones
    
    def _corregir_tipo_dato(self, correccion: ErrorReport):
        """Corrige el tipo de datos de una columna."""
        columna = correccion.columna
        
        if columna not in self.df_corregido.columns:
            self._registrar_error_correccion(correccion, f"Columna {columna} no existe")
            return
        
        try:
            serie_original = self.df_corregido[columna]
            
            # Detectar el tipo objetivo basado en el contenido
            tipo_objetivo = self._detectar_tipo_objetivo(serie_original)
            
            if tipo_objetivo == 'numerico':
                self.df_corregido[columna], exitos = self._convertir_a_numerico(serie_original)
            elif tipo_objetivo == 'fecha':
                self.df_corregido[columna], exitos = self._convertir_a_fecha(serie_original)
            elif tipo_objetivo == 'booleano':
                self.df_corregido[columna], exitos = self._convertir_a_booleano(serie_original)
            else:
                self.df_corregido[columna] = serie_original.astype(str)
                exitos = len(serie_original.dropna())
            
            self._registrar_operacion(
                'conversion_tipo',
                columna,
                f"Conversión a tipo {tipo_objetivo}",
                exitos
            )
            
        except Exception as e:
            self._registrar_error_correccion(correccion, f"Error convirtiendo tipo: {str(e)}")
    
    def _detectar_tipo_objetivo(self, serie: pd.Series) -> str:
        """Detecta el tipo de datos objetivo para una columna."""
        serie_limpia = serie.dropna().astype(str)
        
        if len(serie_limpia) == 0:
            return 'texto'
        
        # Revisar muestra de valores
        muestra = serie_limpia.head(100)
        
        # Intentar numérico
        try:
            pd.to_numeric(muestra, errors='raise')
            return 'numerico'
        except:
            pass
        
        # Intentar fecha
        try:
            pd.to_datetime(muestra, errors='raise')
            return 'fecha'
        except:
            pass
        
        # Revisar booleano
        valores_unicos = set(muestra.str.lower())
        if valores_unicos.issubset({'true', 'false', '1', '0', 'yes', 'no', 'sí', 'no', 'si'}):
            return 'booleano'
        
        return 'texto'
    
    def _convertir_a_numerico(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Convierte una serie a numérico."""
        try:
            serie_numerica = pd.to_numeric(serie, errors='coerce')
            exitos = serie_numerica.notna().sum() - serie.notna().sum() + len(serie.dropna())
            return serie_numerica, int(exitos)
        except:
            return serie, 0
    
    def _convertir_a_fecha(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Convierte una serie a fecha."""
        try:
            serie_fecha = pd.to_datetime(serie, errors='coerce')
            exitos = serie_fecha.notna().sum()
            return serie_fecha, int(exitos)
        except:
            return serie, 0
    
    def _convertir_a_booleano(self, serie: pd.Series) -> Tuple[pd.Series, int]:
        """Convierte una serie a booleano."""
        try:
            mapeo_bool = {
                'true': True, 'false': False,
                '1': True, '0': False,
                'yes': True, 'no': False,
                'sí': True, 'no': False,
                'si': True
            }
            
            serie_bool = serie.astype(str).str.lower().map(mapeo_bool)
            exitos = serie_bool.notna().sum()
            return serie_bool, int(exitos)
        except:
            return serie, 0
    
    def _marcar_outliers(self, correccion: ErrorReport):
        """Marca outliers con una columna flag sin eliminarlos."""
        columna = correccion.columna
        
        if columna not in self.df_corregido.columns:
            self._registrar_error_correccion(correccion, f"Columna {columna} no existe")
            return
        
        try:
            nombre_flag = f"{columna}_outlier_flag"
            
            # Crear columna de flags inicializada en False
            self.df_corregido[nombre_flag] = False
            
            # Marcar outliers especificados
            if correccion.filas_afectadas:
                # Ajustar índices si el DataFrame cambió de tamaño
                indices_validos = [idx for idx in correccion.filas_afectadas 
                                 if idx < len(self.df_corregido)]
                
                self.df_corregido.loc[indices_validos, nombre_flag] = True
                
                outliers_marcados = len(indices_validos)
            else:
                outliers_marcados = 0
            
            self._registrar_operacion(
                'marcado_outliers',
                columna,
                f"Creación de columna {nombre_flag}",
                outliers_marcados
            )
            
        except Exception as e:
            self._registrar_error_correccion(correccion, f"Error marcando outliers: {str(e)}")
    
    def _registrar_operacion(self, tipo: str, columna: str, descripcion: str, elementos_afectados: int):
        """Registra una operación en el log."""
        self.log_operaciones.append({
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'tipo': tipo,
            'columna': columna,
            'descripcion': descripcion,
            'elementos_afectados': elementos_afectados,
            'estado': 'exitoso'
        })
    
    def _registrar_error_correccion(self, correccion: ErrorReport, error: str):
        """Registra un error durante la corrección."""
        self.log_operaciones.append({
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'tipo': correccion.tipo_error,
            'columna': correccion.columna,
            'descripcion': f"ERROR: {error}",
            'elementos_afectados': 0,
            'estado': 'fallido'
        })
    
    def _calcular_estadisticas_finales(self):
        """Calcula estadísticas de la corrección."""
        self.estadisticas_correccion = {
            'filas_originales': len(self.df_original),
            'filas_finales': len(self.df_corregido),
            'filas_eliminadas': len(self.df_original) - len(self.df_corregido),
            'operaciones_exitosas': len([op for op in self.log_operaciones if op['estado'] == 'exitoso']),
            'operaciones_fallidas': len([op for op in self.log_operaciones if op['estado'] == 'fallido']),
            'total_elementos_afectados': sum(op['elementos_afectados'] for op in self.log_operaciones),
            'columnas_nuevas': [col for col in self.df_corregido.columns if col not in self.df_original.columns]
        }


def aplicar_correcciones(df: pd.DataFrame, correcciones: List[ErrorReport]) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Función principal para aplicar correcciones a un DataFrame.
    
    Args:
        df: DataFrame original
        correcciones: Lista de correcciones a aplicar
        
    Returns:
        Tuple[pd.DataFrame, List[Dict]]: DataFrame corregido y log de operaciones
    """
    corrector = CorrectoresDatos(df)
    return corrector.aplicar_correcciones(correcciones)


def obtener_estadisticas_correccion(df_original: pd.DataFrame, df_corregido: pd.DataFrame) -> Dict[str, Any]:
    """
    Calcula estadísticas comparativas entre DataFrame original y corregido.
    
    Args:
        df_original: DataFrame antes de correcciones
        df_corregido: DataFrame después de correcciones
        
    Returns:
        Dict: Estadísticas comparativas
    """
    return {
        'filas': {
            'original': len(df_original),
            'corregido': len(df_corregido),
            'diferencia': len(df_original) - len(df_corregido)
        },
        'nulos': {
            'original': df_original.isnull().sum().sum(),
            'corregido': df_corregido.isnull().sum().sum(),
            'reduccion': df_original.isnull().sum().sum() - df_corregido.isnull().sum().sum()
        },
        'columnas': {
            'original': len(df_original.columns),
            'corregido': len(df_corregido.columns),
            'nuevas': [col for col in df_corregido.columns if col not in df_original.columns]
        }
    }