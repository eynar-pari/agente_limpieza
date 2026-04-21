"""
Generador de datos de prueba para el Agente de Limpieza de Datos
Simula datos de una Encuesta de Hogares con errores introducidos de forma controlada.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from faker import Faker
import os


def generar_dataset_prueba(num_filas: int = 500, archivo_salida: str = "datos_prueba_ine.csv") -> str:
    """
    Genera un dataset de prueba con errores controlados.
    
    Args:
        num_filas: Número de filas a generar
        archivo_salida: Nombre del archivo CSV de salida
        
    Returns:
        str: Ruta del archivo generado
    """
    fake = Faker('es_ES')  # Faker en español
    random.seed(42)  # Para reproducibilidad
    np.random.seed(42)
    
    print(f"🏗️ Generando dataset de prueba con {num_filas} filas...")
    
    # Datos base limpios
    datos = {
        'FOLIO': [],
        'DEPTO': [],
        'AREA': [],
        'EDAD': [],
        'YLAB': [],
        'FECHA_ENCUESTA': [],
        'NIVEL_EDU': [],
        'GASTO_EDU': []
    }
    
    # Listas de valores para generar datos realistas
    departamentos_bolivia = [
        'La Paz', 'Santa Cruz', 'Cochabamba', 'Oruro', 'Potosí', 
        'Tarija', 'Chuquisaca', 'Beni', 'Pando'
    ]
    
    niveles_educacion = [
        'Sin educación', 'Primaria', 'Secundaria', 'Técnico', 
        'Universitario', 'Posgrado'
    ]
    
    areas = ['Urbano', 'Rural']
    
    # Generar datos base
    for i in range(num_filas):
        # FOLIO: Identificador de hogar
        datos['FOLIO'].append(f"HOG{i+1:05d}")
        
        # DEPTO: Departamento
        datos['DEPTO'].append(random.choice(departamentos_bolivia))
        
        # AREA: Área urbana/rural
        datos['AREA'].append(random.choice(areas))
        
        # EDAD: Edad de la persona
        edad = max(0, int(np.random.normal(35, 15)))  # Distribución normal centrada en 35
        datos['EDAD'].append(edad)
        
        # YLAB: Ingreso laboral (en Bolivianos)
        # Distribución log-normal para simular ingresos reales
        ingreso_base = np.random.lognormal(8, 1)  # Media aproximada 3000 Bs
        datos['YLAB'].append(round(ingreso_base, 2))
        
        # FECHA_ENCUESTA: Fecha de encuesta
        fecha_base = datetime(2023, 1, 1)
        dias_aleatorios = random.randint(0, 365)
        fecha = fecha_base + timedelta(days=dias_aleatorios)
        datos['FECHA_ENCUESTA'].append(fecha.strftime('%Y-%m-%d'))
        
        # NIVEL_EDU: Nivel educativo
        datos['NIVEL_EDU'].append(random.choice(niveles_educacion))
        
        # GASTO_EDU: Gasto en educación
        gasto = max(0, np.random.normal(500, 200))  # Promedio 500 Bs
        datos['GASTO_EDU'].append(round(gasto, 2))
    
    # Crear DataFrame base
    df = pd.DataFrame(datos)
    
    # Introducir errores controlados
    print("🐛 Introduciendo errores controlados...")
    
    # 1. FOLIO: Algunos almacenados como float
    indices_folio_float = random.sample(range(num_filas), 25)
    for idx in indices_folio_float:
        # Convertir a número eliminando prefijo
        numero_folio = int(df.iloc[idx]['FOLIO'].replace('HOG', ''))
        df.iloc[idx, df.columns.get_loc('FOLIO')] = float(numero_folio)
    
    # 2. DEPTO: Variaciones tipográficas
    variaciones_depto = {
        'Santa Cruz': ['santa cruz', 'SANTA CRUZ', 'Santa-Cruz', 'Sta Cruz', 'SC'],
        'La Paz': ['la paz', 'LA PAZ', 'La-Paz', 'Lpz'],
        'Cochabamba': ['cochabamba', 'COCHABAMBA', 'Cbba', 'Cochamba']
    }
    
    for depto_original, variaciones in variaciones_depto.items():
        indices_depto = df[df['DEPTO'] == depto_original].index.tolist()
        if indices_depto:
            # Cambiar algunos a variaciones tipográficas  
            num_cambios = min(8, len(indices_depto))
            indices_cambiar = random.sample(indices_depto, num_cambios)
            for idx in indices_cambiar:
                df.iloc[idx, df.columns.get_loc('DEPTO')] = random.choice(variaciones)
    
    # 3. AREA: Inconsistencias
    variaciones_area = {
        'Urbano': ['urbano', 'URBANO', 'U', '1', 'Urbana'],
        'Rural': ['rural', 'RURAL', 'R', '0', 'Campo']
    }
    
    for area_original, variaciones in variaciones_area.items():
        indices_area = df[df['AREA'] == area_original].index.tolist()
        if indices_area:
            num_cambios = min(10, len(indices_area))
            indices_cambiar = random.sample(indices_area, num_cambios)
            for idx in indices_cambiar:
                df.iloc[idx, df.columns.get_loc('AREA')] = random.choice(variaciones)
    
    # 4. EDAD: Nulos y outliers extremos
    # Nulos
    indices_edad_nulos = random.sample(range(num_filas), 15)
    for idx in indices_edad_nulos:
        df.iloc[idx, df.columns.get_loc('EDAD')] = np.nan
    
    # Outliers extremos
    indices_edad_outliers = random.sample(range(num_filas), 10)
    outliers_edad = [999, -5, 150, 200, -10]
    for i, idx in enumerate(indices_edad_outliers):
        outlier_value = outliers_edad[i % len(outliers_edad)]
        df.iloc[idx, df.columns.get_loc('EDAD')] = outlier_value
    
    # 5. YLAB: Nulos, outliers, coma en lugar de punto
    # Nulos  
    indices_ylab_nulos = random.sample(range(num_filas), 20)
    for idx in indices_ylab_nulos:
        df.iloc[idx, df.columns.get_loc('YLAB')] = np.nan
    
    # Outliers extremos
    indices_ylab_outliers = random.sample(range(num_filas), 8)
    outliers_ylab = [999999, -1000, 0.01, 888888]
    for i, idx in enumerate(indices_ylab_outliers):
        df.iloc[idx, df.columns.get_loc('YLAB')] = outliers_ylab[i % len(outliers_ylab)]
    
    # Coma en lugar de punto decimal
    indices_ylab_coma = random.sample(range(num_filas), 15)
    for idx in indices_ylab_coma:
        valor_original = df.iloc[idx]['YLAB']
        if pd.notna(valor_original):
            valor_con_coma = str(valor_original).replace('.', ',')
            df.iloc[idx, df.columns.get_loc('YLAB')] = valor_con_coma
    
    # 6. FECHA_ENCUESTA: Múltiples formatos
    formatos_fecha = [
        lambda d: d,  # Formato original YYYY-MM-DD
        lambda d: datetime.strptime(d, '%Y-%m-%d').strftime('%d/%m/%Y'),  # DD/MM/YYYY
        lambda d: datetime.strptime(d, '%Y-%m-%d').strftime('%m-%d-%Y'),  # MM-DD-YYYY
        lambda d: datetime.strptime(d, '%Y-%m-%d').strftime('%d-%m-%y'),  # DD-MM-YY
    ]
    
    indices_fecha_formato = random.sample(range(num_filas), 40)
    for idx in indices_fecha_formato:
        fecha_original = df.iloc[idx]['FECHA_ENCUESTA']
        formato_elegido = random.choice(formatos_fecha)
        try:
            nueva_fecha = formato_elegido(fecha_original)
            df.iloc[idx, df.columns.get_loc('FECHA_ENCUESTA')] = nueva_fecha
        except:
            pass  # Mantener fecha original si hay error
    
    # 7. NIVEL_EDU: Duplicados tipográficos
    variaciones_educacion = {
        'Primaria': ['primaria', 'PRIMARIA', 'Primario', 'Básica'],
        'Secundaria': ['secundaria', 'SECUNDARIA', 'Secundario', 'Media'],
        'Universitario': ['universitario', 'UNIVERSITARIO', 'Universidad', 'Superior']
    }
    
    for nivel_original, variaciones in variaciones_educacion.items():
        indices_nivel = df[df['NIVEL_EDU'] == nivel_original].index.tolist()
        if indices_nivel:
            num_cambios = min(8, len(indices_nivel))
            indices_cambiar = random.sample(indices_nivel, num_cambios)
            for idx in indices_cambiar:
                df.iloc[idx, df.columns.get_loc('NIVEL_EDU')] = random.choice(variaciones)
    
    # 8. GASTO_EDU: Nulos en el 15% de registros
    num_nulos_gasto = int(num_filas * 0.15)
    indices_gasto_nulos = random.sample(range(num_filas), num_nulos_gasto)
    for idx in indices_gasto_nulos:
        df.iloc[idx, df.columns.get_loc('GASTO_EDU')] = np.nan
    
    # 9. Introducir duplicados exactos (30 duplicados)
    print("🔄 Introduciendo duplicados exactos...")
    indices_para_duplicar = random.sample(range(num_filas), 15)
    filas_duplicadas = []
    
    for idx in indices_para_duplicar:
        fila_original = df.iloc[idx].copy()
        filas_duplicadas.append(fila_original)
        filas_duplicadas.append(fila_original.copy())  # Duplicado exacto
    
    # Agregar filas duplicadas al final
    df_duplicados = pd.DataFrame(filas_duplicadas)
    df = pd.concat([df, df_duplicados], ignore_index=True)
    
    print(f"📊 Dataset generado:")
    print(f"   • Total filas: {len(df)}")
    print(f"   • Filas originales: {num_filas}")
    print(f"   • Duplicados añadidos: {len(filas_duplicadas)}")
    print(f"   • Errores introducidos por tipo:")
    
    # Contar errores para reporte
    errores_contados = {
        'FOLIO como float': len(indices_folio_float),
        'Variaciones DEPTO': sum(len(random.sample(df[df['DEPTO'] == d].index.tolist(), min(8, len(df[df['DEPTO'] == d])))) for d in variaciones_depto.keys()),
        'Inconsistencias AREA': sum(len(random.sample(df[df['AREA'] == a].index.tolist(), min(10, len(df[df['AREA'] == a])))) for a in variaciones_area.keys()),
        'Nulos EDAD': len(indices_edad_nulos),
        'Outliers EDAD': len(indices_edad_outliers),
        'Nulos YLAB': len(indices_ylab_nulos),
        'Outliers YLAB': len(indices_ylab_outliers),
        'Formato coma YLAB': len(indices_ylab_coma),
        'Múltiples formatos FECHA': len(indices_fecha_formato),
        'Variaciones NIVEL_EDU': sum(len(random.sample(df[df['NIVEL_EDU'] == n].index.tolist(), min(8, len(df[df['NIVEL_EDU'] == n])))) for n in variaciones_educacion.keys()),
        'Nulos GASTO_EDU': num_nulos_gasto,
        'Duplicados exactos': len(filas_duplicadas)
    }
    
    for tipo_error, cantidad in errores_contados.items():
        print(f"     - {tipo_error}: {cantidad}")
    
    # Guardar archivo
    ruta_completa = os.path.join(os.getcwd(), archivo_salida)
    df.to_csv(ruta_completa, index=False, encoding='utf-8')
    
    print(f"💾 Dataset guardado en: {ruta_completa}")
    print(f"📈 Estadísticas finales:")
    print(f"   • Total nulos: {df.isnull().sum().sum()}")
    print(f"   • Filas únicas: {len(df.drop_duplicates())}")
    print(f"   • Filas duplicadas: {len(df) - len(df.drop_duplicates())}")
    
    return ruta_completa


def mostrar_resumen_dataset(archivo_csv: str):
    """Muestra un resumen del dataset generado."""
    try:
        df = pd.read_csv(archivo_csv)
        
        print("\n📋 RESUMEN DEL DATASET GENERADO")
        print("=" * 50)
        print(f"Archivo: {archivo_csv}")
        print(f"Filas: {len(df)}")
        print(f"Columnas: {len(df.columns)}")
        print(f"Columnas: {', '.join(df.columns)}")
        print()
        
        print("📊 INFORMACIÓN POR COLUMNA:")
        print("-" * 30)
        for columna in df.columns:
            nulos = df[columna].isnull().sum()
            unicos = df[columna].nunique()
            tipo = str(df[columna].dtype)
            
            print(f"• {columna}:")
            print(f"  - Tipo: {tipo}")
            print(f"  - Nulos: {nulos} ({nulos/len(df)*100:.1f}%)")
            print(f"  - Únicos: {unicos}")
            
            # Mostrar valores únicos si son pocos
            if unicos <= 15 and columna in ['DEPTO', 'AREA', 'NIVEL_EDU']:
                valores = df[columna].value_counts().head(10)
                print(f"  - Top valores: {dict(valores)}")
            print()
        
        print("🔍 DUPLICADOS:")
        duplicados = df.duplicated().sum()
        print(f"• Filas duplicadas: {duplicados}")
        print(f"• Filas únicas: {len(df) - duplicados}")
        
        print("\n✅ Dataset listo para pruebas del agente de limpieza!")
        
    except Exception as e:
        print(f"❌ Error leyendo el archivo: {str(e)}")


def main():
    """Función principal para generar el dataset de prueba."""
    print("🏗️ GENERADOR DE DATOS DE PRUEBA")
    print("Simulando Encuesta de Hogares INE Bolivia con errores controlados")
    print("=" * 60)
    
    # Generar dataset
    archivo_generado = generar_dataset_prueba(
        num_filas=500,
        archivo_salida="datos_prueba_ine.csv"
    )
    
    # Mostrar resumen
    mostrar_resumen_dataset(archivo_generado)
    
    print(f"\n🎯 PRÓXIMOS PASOS:")
    print(f"1. Ejecuta la aplicación Streamlit: streamlit run app.py")
    print(f"2. Sube el archivo: {archivo_generado}")
    print(f"3. Proporciona tu API key de Anthropic")
    print(f"4. Inicia el análisis del agente")


if __name__ == "__main__":
    main()