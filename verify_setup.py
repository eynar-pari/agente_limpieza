"""
Script de verificación del Agente de Limpieza de Datos
Valida que todos los módulos estén correctamente instalados y configurados.
"""

import sys
import os
import importlib.util
from pathlib import Path


def verificar_python_version():
    """Verifica que la versión de Python sea compatible."""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Versión de Python compatible")
        return True
    else:
        print("❌ Se requiere Python 3.8 o superior")
        return False


def verificar_dependencias():
    """Verifica que todas las dependencias estén instaladas."""
    dependencias_requeridas = [
        'streamlit',
        'langchain',
        'langchain_anthropic', 
        'anthropic',
        'pandas',
        'numpy',
        'scipy',
        'python-dotenv'
    ]
    
    dependencias_ok = True
    print("📦 Verificando dependencias...")
    
    for dep in dependencias_requeridas:
        try:
            # Algunos casos especiales de import
            if dep == 'python-dotenv':
                import dotenv
                version = getattr(dotenv, '__version__', 'desconocida')
            elif dep == 'langchain_anthropic':
                import langchain_anthropic
                version = getattr(langchain_anthropic, '__version__', 'desconocida')
            else:
                module = importlib.import_module(dep)
                version = getattr(module, '__version__', 'desconocida')
            
            print(f"✅ {dep}: {version}")
        except ImportError as e:
            print(f"❌ {dep}: No instalado")
            print(f"   Ejecuta: pip install {dep}")
            dependencias_ok = False
    
    return dependencias_ok


def verificar_estructura_archivos():
    """Verifica que todos los archivos necesarios estén presentes."""
    archivos_requeridos = [
        'app.py',
        'generate_test_data.py',
        'requirements.txt',
        '.env.example',
        'README.md',
        'modules/__init__.py',
        'modules/profiler.py',
        'modules/agent.py',
        'modules/corrector.py',
        'modules/explainer.py'
    ]
    
    archivos_ok = True
    print("📁 Verificando estructura de archivos...")
    
    for archivo in archivos_requeridos:
        ruta = Path(archivo)
        if ruta.exists():
            size_kb = ruta.stat().st_size / 1024
            print(f"✅ {archivo}: {size_kb:.1f} KB")
        else:
            print(f"❌ {archivo}: Archivo faltante")
            archivos_ok = False
    
    return archivos_ok


def verificar_imports_modulos():
    """Verifica que los módulos del proyecto se puedan importar."""
    modulos_proyecto = [
        'modules.profiler',
        'modules.agent', 
        'modules.corrector',
        'modules.explainer'
    ]
    
    imports_ok = True
    print("🔧 Verificando imports de módulos del proyecto...")
    
    for modulo in modulos_proyecto:
        try:
            importlib.import_module(modulo)
            print(f"✅ {modulo}: Import exitoso")
        except Exception as e:
            print(f"❌ {modulo}: Error en import - {str(e)}")
            imports_ok = False
    
    return imports_ok


def verificar_configuracion():
    """Verifica la configuración del proyecto."""
    print("⚙️ Verificando configuración...")
    
    # Verificar archivo .env.example
    if Path('.env.example').exists():
        print("✅ .env.example: Presente")
    else:
        print("❌ .env.example: Faltante")
    
    # Verificar si existe .env (opcional)
    if Path('.env').exists():
        print("✅ .env: Configurado (API key puede estar presente)")
    else:
        print("ℹ️ .env: No configurado (puedes usar API key en interfaz)")
    
    return True


def ejecutar_pruebas_basicas():
    """Ejecuta pruebas básicas de funcionalidad."""
    print("🧪 Ejecutando pruebas básicas...")
    
    try:
        # Test básico de profiler con datos dummy
        import pandas as pd
        from modules.profiler import generar_perfil_dataset
        
        # Crear DataFrame de prueba
        df_test = pd.DataFrame({
            'col1': [1, 2, 3, None, 5],
            'col2': ['a', 'b', 'c', 'd', 'e'],
            'col3': [1.1, 2.2, None, 4.4, 5.5]
        })
        
        perfil = generar_perfil_dataset(df_test)
        
        if 'resumen_general' in perfil and 'perfiles_columnas' in perfil:
            print("✅ Profiler: Funcionando correctamente")
        else:
            print("❌ Profiler: Error en estructura de datos")
            return False
        
        # Test básico de corrector
        from modules.corrector import CorrectoresDatos
        corrector = CorrectoresDatos(df_test)
        print("✅ Corrector: Inicialización exitosa")
        
        # Test básico de explainer
        from modules.explainer import GeneradorReportes
        generador = GeneradorReportes()
        print("✅ Explainer: Inicialización exitosa")
        
        return True
        
    except Exception as e:
        print(f"❌ Pruebas básicas: Error - {str(e)}")
        return False


def verificacion_completa():
    """Ejecuta verificación completa del sistema."""
    print("🤖 AGENTE DE LIMPIEZA DE DATOS - VERIFICACIÓN DEL SISTEMA")
    print("=" * 60)
    
    checks = [
        ("Versión de Python", verificar_python_version),
        ("Dependencias", verificar_dependencias),
        ("Estructura de archivos", verificar_estructura_archivos),
        ("Imports de módulos", verificar_imports_modulos),
        ("Configuración", verificar_configuracion),
        ("Pruebas básicas", ejecutar_pruebas_basicas)
    ]
    
    resultados = {}
    
    for nombre, check_func in checks:
        print(f"\n{nombre}:")
        print("-" * 30)
        try:
            resultado = check_func()
            resultados[nombre] = resultado
        except Exception as e:
            print(f"❌ Error inesperado: {str(e)}")
            resultados[nombre] = False
    
    # Resumen final
    print("\n" + "=" * 60)
    print("📋 RESUMEN DE VERIFICACIÓN:")
    print("-" * 30)
    
    all_ok = True
    for nombre, resultado in resultados.items():
        status = "✅ OK" if resultado else "❌ FALLO"
        print(f"{status} {nombre}")
        if not resultado:
            all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("🎉 ¡SISTEMA LISTO!")
        print("Puedes ejecutar: streamlit run app.py")
    else:
        print("⚠️ HAY PROBLEMAS QUE RESOLVER")
        print("Revisa los errores anteriores e instala dependencias faltantes.")
        print("Comando de instalación: pip install -r requirements.txt")
    
    print("\n📖 Para más información, consulta README.md")


if __name__ == "__main__":
    verificacion_completa()