"""
Módulo 4 - Módulo de explicabilidad (explainer.py)
Genera reportes estructurados sobre las correcciones aplicadas y su impacto.
"""

import json
from typing import List, Dict, Any
from datetime import datetime
import pandas as pd
from .agent import ErrorReport


class GeneradorReportes:
    """Clase para generar reportes de explicabilidad de las correcciones aplicadas."""
    
    def __init__(self):
        """Inicializa el generador de reportes."""
        self.timestamp_inicio = None
        self.timestamp_fin = None
        
    def generar_reporte(self, 
                       correcciones: List[ErrorReport], 
                       log_operaciones: List[Dict[str, Any]],
                       df_original: pd.DataFrame = None,
                       df_corregido: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Genera un reporte completo de explicabilidad.
        
        Args:
            correcciones: Lista de correcciones planificadas
            log_operaciones: Log de operaciones ejecutadas
            df_original: DataFrame original (opcional)
            df_corregido: DataFrame corregido (opcional)
            
        Returns:
            Dict: Reporte estructurado completo
        """
        self.timestamp_fin = datetime.now()
        
        reporte = {
            'metadatos': self._generar_metadatos(),
            'resumen_ejecutivo': self._generar_resumen_ejecutivo(correcciones, log_operaciones),
            'detalle_correcciones': self._generar_detalle_correcciones(correcciones, log_operaciones),
            'metricas_impacto': self._generar_metricas_impacto(df_original, df_corregido, log_operaciones),
            'recomendaciones': self._generar_recomendaciones(correcciones, log_operaciones),
            'estadisticas_tecnicas': self._generar_estadisticas_tecnicas(log_operaciones)
        }
        
        return reporte
    
    def _generar_metadatos(self) -> Dict[str, Any]:
        """Genera metadatos del reporte."""
        return {
            'fecha_generacion': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'version_agente': '1.0.0',
            'tiempo_procesamiento_segundos': self._calcular_tiempo_procesamiento(),
            'generado_por': 'Agente Inteligente de Limpieza de Datos'
        }
    
    def _calcular_tiempo_procesamiento(self) -> float:
        """Calcula el tiempo de procesamiento total."""
        if self.timestamp_inicio and self.timestamp_fin:
            delta = self.timestamp_fin - self.timestamp_inicio
            return round(delta.total_seconds(), 2)
        return 0.0
    
    def iniciar_temporizador(self):
        """Inicia el temporizador para medir tiempo de procesamiento."""
        self.timestamp_inicio = datetime.now()
    
    def _generar_resumen_ejecutivo(self, correcciones: List[ErrorReport], log_operaciones: List[Dict]) -> Dict[str, Any]:
        """Genera el resumen ejecutivo del reporte."""
        # Contar errores por tipo
        errores_por_tipo = {}
        for correccion in correcciones:
            tipo = correccion.tipo_error
            if tipo not in errores_por_tipo:
                errores_por_tipo[tipo] = 0
            errores_por_tipo[tipo] += 1
        
        # Contar operaciones exitosas y fallidas
        operaciones_exitosas = len([op for op in log_operaciones if op.get('estado') == 'exitoso'])
        operaciones_fallidas = len([op for op in log_operaciones if op.get('estado') == 'fallido'])
        
        # Calcular elementos afectados totales
        elementos_afectados = sum(op.get('elementos_afectados', 0) for op in log_operaciones)
        
        return {
            'total_errores_detectados': len(correcciones),
            'errores_por_tipo': errores_por_tipo,
            'operaciones_ejecutadas': len(log_operaciones),
            'operaciones_exitosas': operaciones_exitosas,
            'operaciones_fallidas': operaciones_fallidas,
            'tasa_exito': round((operaciones_exitosas / len(log_operaciones)) * 100, 1) if log_operaciones else 0,
            'total_elementos_afectados': elementos_afectados,
            'estado_general': self._determinar_estado_general(operaciones_exitosas, operaciones_fallidas)
        }
    
    def _determinar_estado_general(self, exitosas: int, fallidas: int) -> str:
        """Determina el estado general del proceso de corrección."""
        if fallidas == 0:
            return "Completado exitosamente"
        elif fallidas < exitosas:
            return "Completado con advertencias"
        else:
            return "Completado con errores"
    
    def _generar_detalle_correcciones(self, correcciones: List[ErrorReport], log_operaciones: List[Dict]) -> List[Dict[str, Any]]:
        """Genera el detalle de cada corrección aplicada."""
        detalle = []
        
        # Crear un mapeo de operaciones por tipo y columna para facilitar la búsqueda
        ops_mapa = {}
        for op in log_operaciones:
            clave = (op.get('tipo', ''), op.get('columna', ''))
            if clave not in ops_mapa:
                ops_mapa[clave] = []
            ops_mapa[clave].append(op)
        
        for i, correccion in enumerate(correcciones, 1):
            # Buscar operación correspondiente
            operacion = self._encontrar_operacion_correspondiente(correccion, ops_mapa)
            
            detalle_correccion = {
                'id_correccion': i,
                'tipo_error': correccion.tipo_error,
                'columna_afectada': correccion.columna,
                'problema_detectado': correccion.descripcion,
                'solucion_aplicada': correccion.correccion_propuesta,
                'justificacion_tecnica': correccion.justificacion,
                'nivel_confianza': correccion.confianza,
                'filas_afectadas': len(correccion.filas_afectadas),
                'estado_ejecucion': operacion.get('estado', 'no_ejecutado') if operacion else 'no_encontrado',
                'elementos_procesados': operacion.get('elementos_afectados', 0) if operacion else 0,
                'timestamp_ejecucion': operacion.get('timestamp', '') if operacion else '',
                'impacto_estimado': self._calcular_impacto_estimado(correccion),
                'categoria_problema': self._categorizar_problema(correccion.tipo_error)
            }
            
            detalle.append(detalle_correccion)
        
        return detalle
    
    def _encontrar_operacion_correspondiente(self, correccion: ErrorReport, ops_mapa: Dict) -> Dict:
        """Encuentra la operación correspondiente a una corrección."""
        # Mapeo de tipos de error a tipos de operación
        mapeo_tipos = {
            'nulo': 'imputacion_nulos',
            'duplicado': 'eliminacion_duplicados',
            'formato': 'normalizacion_formato',
            'tipo_dato': 'conversion_tipo',
            'outlier': 'marcado_outliers'
        }
        
        tipo_operacion = mapeo_tipos.get(correccion.tipo_error, correccion.tipo_error)
        clave = (tipo_operacion, correccion.columna)
        
        operaciones = ops_mapa.get(clave, [])
        return operaciones[0] if operaciones else {}
    
    def _calcular_impacto_estimado(self, correccion: ErrorReport) -> str:
        """Calcula el impacto estimado de una corrección."""
        filas_afectadas = len(correccion.filas_afectadas)
        
        if filas_afectadas == 0:
            return "Sin impacto"
        elif filas_afectadas < 10:
            return "Impacto bajo"
        elif filas_afectadas < 100:
            return "Impacto medio"
        else:
            return "Impacto alto"
    
    def _categorizar_problema(self, tipo_error: str) -> str:
        """Categoriza el tipo de problema para mejor comprensión."""
        categorias = {
            'nulo': 'Calidad de Datos - Completitud',
            'duplicado': 'Integridad de Datos - Unicidad',
            'formato': 'Consistencia de Datos - Formato',
            'tipo_dato': 'Estructura de Datos - Tipos',
            'outlier': 'Calidad de Datos - Valores Atípicos'
        }
        
        return categorias.get(tipo_error, 'Otro')
    
    def _generar_metricas_impacto(self, df_original: pd.DataFrame, df_corregido: pd.DataFrame, log_operaciones: List[Dict]) -> Dict[str, Any]:
        """Genera métricas de impacto de las correcciones."""
        if df_original is None or df_corregido is None:
            return {
                'porcentaje_celdas_afectadas': 'No calculado',
                'reduccion_nulos': 'No calculado',
                'cambio_filas': 'No calculado',
                'nuevas_columnas': 'No calculado'
            }
        
        total_celdas_original = df_original.shape[0] * df_original.shape[1]
        elementos_afectados = sum(op.get('elementos_afectados', 0) for op in log_operaciones)
        
        porcentaje_celdas_afectadas = round((elementos_afectados / total_celdas_original) * 100, 2)
        
        # Calcular reducción de nulos
        nulos_original = df_original.isnull().sum().sum()
        nulos_corregido = df_corregido.isnull().sum().sum()
        reduccion_nulos = nulos_original - nulos_corregido
        
        # Calcular cambio en número de filas
        cambio_filas = len(df_original) - len(df_corregido)
        
        # Identificar nuevas columnas
        nuevas_columnas = [col for col in df_corregido.columns if col not in df_original.columns]
        
        return {
            'porcentaje_celdas_afectadas': porcentaje_celdas_afectadas,
            'elementos_procesados': elementos_afectados,
            'reduccion_nulos': {
                'absoluta': reduccion_nulos,
                'porcentual': round((reduccion_nulos / nulos_original) * 100, 1) if nulos_original > 0 else 0
            },
            'cambio_filas': {
                'eliminadas': cambio_filas,
                'porcentaje': round((cambio_filas / len(df_original)) * 100, 2) if len(df_original) > 0 else 0
            },
            'nuevas_columnas': {
                'cantidad': len(nuevas_columnas),
                'nombres': nuevas_columnas
            },
            'mejora_calidad_datos': self._calcular_mejora_calidad(df_original, df_corregido)
        }
    
    def _calcular_mejora_calidad(self, df_original: pd.DataFrame, df_corregido: pd.DataFrame) -> str:
        """Calcula la mejora en la calidad de los datos."""
        if df_original is None or df_corregido is None:
            return "No calculado"
        
        # Score simple basado en reducción de nulos y problemas
        nulos_original = df_original.isnull().sum().sum()
        nulos_corregido = df_corregido.isnull().sum().sum()
        
        total_celdas = df_original.shape[0] * df_original.shape[1]
        
        if total_celdas == 0:
            return "No calculado"
        
        porcentaje_nulos_original = (nulos_original / total_celdas) * 100
        porcentaje_nulos_corregido = (nulos_corregido / total_celdas) * 100
        
        mejora = porcentaje_nulos_original - porcentaje_nulos_corregido
        
        if mejora > 10:
            return "Mejora significativa"
        elif mejora > 5:
            return "Mejora moderada"
        elif mejora > 0:
            return "Mejora ligera"
        else:
            return "Sin mejora medible"
    
    def _generar_recomendaciones(self, correcciones: List[ErrorReport], log_operaciones: List[Dict]) -> List[str]:
        """Genera recomendaciones basadas en los errores detectados y correcciones aplicadas."""
        recomendaciones = []
        
        # Analizar tipos de errores más frecuentes
        tipos_errores = [corr.tipo_error for corr in correcciones]
        tipos_frecuentes = {tipo: tipos_errores.count(tipo) for tipo in set(tipos_errores)}
        
        # Recomendaciones específicas por tipo de error
        if tipos_frecuentes.get('nulo', 0) > 0:
            recomendaciones.append(
                "Implementar validaciones de entrada para reducir valores nulos en futuras cargas de datos."
            )
        
        if tipos_frecuentes.get('duplicado', 0) > 0:
            recomendaciones.append(
                "Establecer llaves primarias o índices únicos en el sistema de origen para prevenir duplicados."
            )
        
        if tipos_frecuentes.get('formato', 0) > 0:
            recomendaciones.append(
                "Estandarizar formatos de entrada mediante catálogos de valores válidos y validaciones."
            )
        
        if tipos_frecuentes.get('tipo_dato', 0) > 0:
            recomendaciones.append(
                "Revisar el esquema de base de datos para alinear tipos de datos con el uso real."
            )
        
        if tipos_frecuentes.get('outlier', 0) > 0:
            recomendaciones.append(
                "Investigar la fuente de valores atípicos antes de procesamiento futuro de datos."
            )
        
        # Recomendaciones generales
        operaciones_fallidas = len([op for op in log_operaciones if op.get('estado') == 'fallido'])
        if operaciones_fallidas > 0:
            recomendaciones.append(
                f"Revisar las {operaciones_fallidas} operaciones que fallaron para identificar problemas sistemáticos."
            )
        
        # Recomendación sobre monitoreo
        recomendaciones.append(
            "Implementar monitoreo continuo de calidad de datos para detectar problemas tempranamente."
        )
        
        return recomendaciones
    
    def _generar_estadisticas_tecnicas(self, log_operaciones: List[Dict]) -> Dict[str, Any]:
        """Genera estadísticas técnicas detalladas."""
        return {
            'tipos_operaciones': list(set(op.get('tipo', '') for op in log_operaciones)),
            'operaciones_por_tipo': {
                tipo: len([op for op in log_operaciones if op.get('tipo') == tipo])
                for tipo in set(op.get('tipo', '') for op in log_operaciones)
            },
            'columnas_modificadas': list(set(op.get('columna', '') for op in log_operaciones if op.get('columna'))),
            'total_elementos_procesados': sum(op.get('elementos_afectados', 0) for op in log_operaciones),
            'promedio_elementos_por_operacion': round(
                sum(op.get('elementos_afectados', 0) for op in log_operaciones) / len(log_operaciones), 2
            ) if log_operaciones else 0
        }
    
    def exportar_json(self, reporte: Dict[str, Any], ruta_archivo: str) -> bool:
        """
        Exporta el reporte en formato JSON.
        
        Args:
            reporte: Reporte a exportar
            ruta_archivo: Ruta donde guardar el archivo
            
        Returns:
            bool: True si se exportó exitosamente
        """
        try:
            with open(ruta_archivo, 'w', encoding='utf-8') as archivo:
                json.dump(reporte, archivo, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Error exportando JSON: {str(e)}")
            return False
    
    def exportar_markdown(self, reporte: Dict[str, Any], ruta_archivo: str) -> bool:
        """
        Exporta el reporte en formato Markdown.
        
        Args:
            reporte: Reporte a exportar
            ruta_archivo: Ruta donde guardar el archivo
            
        Returns:
            bool: True si se exportó exitosamente
        """
        try:
            contenido_md = self._generar_contenido_markdown(reporte)
            
            with open(ruta_archivo, 'w', encoding='utf-8') as archivo:
                archivo.write(contenido_md)
            return True
        except Exception as e:
            print(f"Error exportando Markdown: {str(e)}")
            return False
    
    def _generar_contenido_markdown(self, reporte: Dict[str, Any]) -> str:
        """Genera el contenido en formato Markdown del reporte."""
        md = []
        
        # Título y metadatos
        md.append("# 📊 Reporte de Limpieza Automática de Datos")
        md.append(f"**Fecha de generación:** {reporte['metadatos']['fecha_generacion']}")
        md.append(f"**Tiempo de procesamiento:** {reporte['metadatos']['tiempo_procesamiento_segundos']} segundos")
        md.append(f"**Generado por:** {reporte['metadatos']['generado_por']}")
        md.append("")
        
        # Resumen ejecutivo
        resumen = reporte['resumen_ejecutivo']
        md.append("## 🎯 Resumen Ejecutivo")
        md.append(f"- **Total de errores detectados:** {resumen['total_errores_detectados']}")
        md.append(f"- **Operaciones ejecutadas:** {resumen['operaciones_ejecutadas']}")
        md.append(f"- **Tasa de éxito:** {resumen['tasa_exito']}%")
        md.append(f"- **Estado general:** {resumen['estado_general']}")
        md.append("")
        
        # Errores por tipo
        md.append("### Errores por Tipo")
        for tipo, cantidad in resumen['errores_por_tipo'].items():
            md.append(f"- **{tipo.title()}:** {cantidad}")
        md.append("")
        
        # Métricas de impacto
        if 'metricas_impacto' in reporte:
            impacto = reporte['metricas_impacto']
            md.append("## 📈 Métricas de Impacto")
            if isinstance(impacto.get('porcentaje_celdas_afectadas'), (int, float)):
                md.append(f"- **Porcentaje de celdas afectadas:** {impacto['porcentaje_celdas_afectadas']}%")
            if isinstance(impacto.get('reduccion_nulos'), dict):
                red_nulos = impacto['reduccion_nulos']
                md.append(f"- **Reducción de nulos:** {red_nulos['absoluta']} ({red_nulos['porcentual']}%)")
            md.append("")
        
        # Detalle de correcciones
        md.append("## 🔧 Detalle de Correcciones")
        for detalle in reporte['detalle_correcciones']:
            md.append(f"### {detalle['id_correccion']}. {detalle['categoria_problema']}")
            md.append(f"**Columna:** {detalle['columna_afectada']}")
            md.append(f"**Problema:** {detalle['problema_detectado']}")
            md.append(f"**Solución:** {detalle['solucion_aplicada']}")
            md.append(f"**Estado:** {detalle['estado_ejecucion']}")
            md.append(f"**Confianza:** {detalle['nivel_confianza']}")
            md.append("")
        
        # Recomendaciones
        if 'recomendaciones' in reporte:
            md.append("## 💡 Recomendaciones")
            for recomendacion in reporte['recomendaciones']:
                md.append(f"- {recomendacion}")
            md.append("")
        
        # Pie del documento
        md.append("---")
        md.append("*Reporte generado automáticamente por el Agente Inteligente de Limpieza de Datos*")
        
        return "\n".join(md)


def generar_reporte(correcciones: List[ErrorReport], log_operaciones: List[Dict[str, Any]], 
                   df_original: pd.DataFrame = None, df_corregido: pd.DataFrame = None) -> Dict[str, Any]:
    """
    Función principal para generar un reporte de explicabilidad.
    
    Args:
        correcciones: Lista de correcciones planificadas
        log_operaciones: Log de operaciones ejecutadas
        df_original: DataFrame original (opcional)
        df_corregido: DataFrame corregido (opcional)
        
    Returns:
        Dict: Reporte completo de explicabilidad
    """
    generador = GeneradorReportes()
    return generador.generar_reporte(correcciones, log_operaciones, df_original, df_corregido)


def exportar_reporte_json(reporte: Dict[str, Any], ruta_archivo: str) -> bool:
    """Exporta un reporte a formato JSON."""
    generador = GeneradorReportes()
    return generador.exportar_json(reporte, ruta_archivo)


def exportar_reporte_markdown(reporte: Dict[str, Any], ruta_archivo: str) -> bool:
    """Exporta un reporte a formato Markdown."""
    generador = GeneradorReportes()
    return generador.exportar_markdown(reporte, ruta_archivo)