import pandas as pd
from data_cleaner import RopaDataCleaner
from config import RopaConfig
import json


def print_header(titulo):
    print("\n" + "="*80)
    print(f"  {titulo}")
    print("="*80 + "\n")


def print_subheader(subtitulo):
    print(f"\n>>> {subtitulo}")
    print("-" * 80)


def crear_datos_venturas():
    data = {
        'transaccion_id': [1001, 1002, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011],
        'fecha_venta': ['2024-01-05', '05/01/2024', '05/01/2024', '2024-01-10', '10-01-2024',
                       '2024-01-12', '2024-01-15', '15/01/2024', '2024-01-18', '18-01-2024',
                       '2024-01-20', '20/01/2024'],
        'cliente': ['  JUAN PÉREZ  ', 'juan pérez', 'JUAN PÉREZ', '  Ana García  ', 'maria rodriguez',
                   'MARIA RODRIGUEZ', '  Carlos López  ', 'carlos lopez', 'CARLOS LOPEZ', 'Laura Fernández',
                   'laura fernandez', '  Laura Fernández  '],
        'talla': ['M', 'L', 'L', 'S', 'INVALID', 'm', 'L', 'XL', 'N/A', 'S', 'L', 'M'],
        'color': ['negro', 'NEGRO', 'negro', 'azul', 'purpura', 'AZUL', 'verde', 'VERDE',
                 'rojo', 'ROJO', 'blanco', 'BLANCO'],
        'cantidad': [1, 2, 2, -1, 0, 3, 2, 1, 5, 4, 2, 1],
        'precio_unitario': [35.00, 35.00, 35.00, 60.00, None, 45.00, 25.00, 80.00, 15.00, 35.00, 999, 28.00],
        'descuento': ['0', '10%', '10%', None, '15', '5%', '0', '20%', '0', '10%', '5', '8'],
        'ciudad': ['Bogotá', 'BOGOTÁ', 'Bogotá', 'Medellín', 'medellin', 'LIMA', 'lima',
                  'QUITO', 'Quito', 'Buenos Aires', 'buenos aires', 'Bogotá']
    }
    return pd.DataFrame(data)


def demo_basica():
    print_header("DEMO 1: LIMPIEZA BÁSICA DE DATOS")
    
    df = crear_datos_venturas()
    
    print_subheader("1. Datos Originales (primeras 5 filas)")
    print(df.head())
    print(f"\nTotal de filas: {len(df)}")
    print(f"Total de columnas: {len(df.columns)}")
    
    print_subheader("2. Información de datos originales")
    print(df.info())
    
    print_subheader("3. Valores faltantes por columna")
    print(df.isnull().sum())
    
    print_subheader("4. Inicializando limpiador...")
    cleaner = RopaDataCleaner(df)
    
    print_subheader("5. Removiendo duplicados...")
    cleaner.remove_duplicates(subset=['transaccion_id', 'cliente', 'fecha_venta'])
    print(f"Duplicados removidos: {cleaner.cleaning_report['duplicates_removed']}")
    
    print_subheader("6. Datos después de remover duplicados")
    print(cleaner.get_cleaned_data().head())
    
    return cleaner


def demo_normalizacion_fechas():
    print_header("DEMO 2: NORMALIZACIÓN DE FECHAS")
    
    data = {
        'id': range(1, 9),
        'fecha': [
            '2024-01-15',           # ISO format
            '15/01/2024',           # DD/MM/YYYY
            '15-01-2024',           # DD-MM-YYYY
            '01/15/2024',           # MM/DD/YYYY
            '15.01.2024',           # DD.MM.YYYY
            '2024/01/15',           # YYYY/MM/DD
            '15-Jan-2024',          # DD-Mon-YYYY
            '2024-01-15 14:30:00'   # Con hora
        ]
    }
    df = pd.DataFrame(data)
    
    print_subheader("Fechas en diferentes formatos (ANTES)")
    print(df)
    print(f"Tipo de dato: {df['fecha'].dtype}")
    
    print_subheader("Normalizando a formato estándar...")
    cleaner = RopaDataCleaner(df)
    cleaner.normalize_dates(['fecha'], output_format='%Y-%m-%d')
    
    print_subheader("Fechas normalizadas (DESPUÉS)")
    print(cleaner.get_cleaned_data())
    print(f"Tipo de dato: {cleaner.df['fecha'].dtype}")


def demo_estandarizacion_texto():
    print_header("DEMO 3: ESTANDARIZACIÓN DE TEXTO")
    
    data = {
        'id': range(1, 7),
        'cliente': [
            '  JUAN PÉREZ  ',           # Mayúsculas y espacios
            'maria    garcia',           # Minúsculas y espacios múltiples
            '  Carlos  López  ',        # Mixta con espacios
            'ana    maria    garcía',    # Múltiples espacios internos
            'PEDRO@#RODRIGUEZ',         # Con caracteres especiales
            '   Laura Fernández   '     # Espacios al inicio/final
        ],
        'ciudad': [
            'bogotá', 'BOGOTÁ', 'Bogotá',
            'medellin', 'MEDELLÍN', 'Medellín'
        ]
    }
    df = pd.DataFrame(data)
    
    print_subheader("Texto sin estandarizar (ANTES)")
    for idx, cliente in enumerate(df['cliente'], 1):
        print(f"{idx}. [{cliente}]")
    
    print_subheader("Aplicando estandarización...")
    cleaner = RopaDataCleaner(df)
    cleaner.standardize_text_fields(['cliente', 'ciudad'])
    
    print_subheader("Texto estandarizado (DESPUÉS)")
    for idx, cliente in enumerate(cleaner.df['cliente'], 1):
        print(f"{idx}. [{cliente}]")
    
    print_subheader("Ciudades estandarizadas")
    print(cleaner.df['ciudad'].unique())


def demo_errores_numericos():
    print_header("DEMO 4: CORRECCIÓN DE ERRORES NUMÉRICOS")
    
    data = {
        'producto': ['Camiseta'] * 15,
        'precio': [
            35, 36, 34, 35, 36, 34, 35, 36,
            35, 34, 36, 35, 34, 999, 1000  # Dos outliers
        ],
        'cantidad': [
            2, 3, 1, None, 2, 3, None, 1,
            2, 3, 1, 2, 3, 4, 5
        ]
    }
    df = pd.DataFrame(data)
    
    print_subheader("Datos con problemas (ANTES)")
    print(df)
    print(f"\nEstadísticas de precio:")
    print(df['precio'].describe())
    print(f"\nValores faltantes en cantidad: {df['cantidad'].isnull().sum()}")
    
    print_subheader("Detectando outliers (3 desviaciones estándar)...")
    media = df['precio'].mean()
    std = df['precio'].std()
    print(f"Media: {media:.2f}, Desv. Estándar: {std:.2f}")
    print(f"Rango válido: {media - 3*std:.2f} a {media + 3*std:.2f}")
    
    print_subheader("Aplicando correcciones...")
    cleaner = RopaDataCleaner(df)
    cleaner.fix_numerical_errors(['precio', 'cantidad'], method='median')
    
    print_subheader("Datos corregidos (DESPUÉS)")
    print(cleaner.get_cleaned_data())
    print(f"\nEstadísticas de precio:")
    print(cleaner.df['precio'].describe())
    print(f"\nValores faltantes en cantidad: {cleaner.df['cantidad'].isnull().sum()}")


def demo_validacion_categorias():
    print_header("DEMO 5: VALIDACIÓN DE CATEGORÍAS")
    
    data = {
        'id': range(1, 9),
        'talla': ['S', 'M', 'XL', 'XXXL', 'INVALID', 'm', 'L', 'XS'],
        'color': ['negro', 'BLANCO', 'azul', 'purpura', 'ROJO', 'verde', 'GRIS', 'rosa'],
        'genero': ['Mujer', 'HOMBRE', 'unisex', 'INVALID', 'Niño', 'mujer', 'HOMBRE', 'niña']
    }
    df = pd.DataFrame(data)
    
    print_subheader("Datos antes de validación")
    print(df)
    
    print_subheader("Categorías válidas configuradas")
    print(f"Tallas: {list(RopaConfig.TALLAS_VALIDAS.keys())}")
    print(f"Colores: {', '.join(RopaConfig.COLORES_VALIDOS[:8])}...")
    print(f"Géneros: {', '.join(RopaConfig.GENEROS_VALIDOS)}")
    
    print_subheader("Aplicando validación...")
    cleaner = RopaDataCleaner(df)
    cleaner.validate_categories({
        'talla': list(RopaConfig.TALLAS_VALIDAS.keys()),
        'color': RopaConfig.COLORES_VALIDOS,
        'genero': RopaConfig.GENEROS_VALIDOS
    })
    
    print_subheader("Datos después de validación")
    print(cleaner.get_cleaned_data())
    
    print_subheader("Categorías inválidas encontradas")
    if cleaner.cleaning_report['invalid_categories']:
        print(json.dumps(cleaner.cleaning_report['invalid_categories'], indent=2, default=str))
    else:
        print("✓ Todas las categorías son válidas")


def demo_valores_faltantes():
    print_header("DEMO 6: MANEJO DE VALORES FALTANTES")
    
    data = {
        'id': range(1, 11),
        'cliente': ['Juan', 'Maria', None, 'Carlos', None, 'Ana', None, 'Pedro', 'Laura', None],
        'total': [100, None, 200, 150, None, 180, 220, None, 190, 210],
        'comentarios': [None, None, None, None, None, None, None, None, None, None],  # 100% faltantes
        'ciudad': ['Bogotá', 'Medellín', 'Lima', None, 'Quito', None, 'Bogotá', 'Medellín', 'Lima', 'Quito']
    }
    df = pd.DataFrame(data)
    
    print_subheader("Proporción de valores faltantes (ANTES)")
    missing_prop = df.isnull().sum() / len(df)
    for col in df.columns:
        print(f"{col}: {missing_prop[col]:.1%} ({df[col].isnull().sum()} valores)")
    
    print_subheader("Datos con valores faltantes")
    print(df)
    
    print_subheader("Aplicando manejo de valores faltantes (threshold=50%)...")
    cleaner = RopaDataCleaner(df)
    cleaner.handle_missing_values(threshold=0.5)
    
    print_subheader("Datos después de manejar valores faltantes")
    print(cleaner.get_cleaned_data())
    
    print_subheader("Columnas eliminadas")
    if cleaner.cleaning_report['missing_values_handled']:
        print(f"Eliminadas: {cleaner.cleaning_report['missing_values_handled']}")
    else:
        print("✓ Ninguna columna fue eliminada")


def demo_completa():
    print_header("DEMO 7: LIMPIEZA COMPLETA - FLUJO COMPLETO")
    
    df = crear_datos_venturas()
    
    print_subheader("1. DATOS ORIGINALES")
    print(f"Filas: {len(df)}, Columnas: {len(df.columns)}")
    print(f"Valores faltantes:\n{df.isnull().sum()}")
    
    cleaner = RopaDataCleaner(df)
    stats = cleaner.get_initial_stats()
    
    print_subheader("2. INICIANDO LIMPIEZA")
    
    print("   2.1. Removiendo duplicados...")
    cleaner.remove_duplicates(subset=['transaccion_id', 'cliente', 'fecha_venta'])
    print(f"       ✓ Duplicados removidos: {cleaner.cleaning_report['duplicates_removed']}")
    
    print("   2.2. Normalizando fechas...")
    cleaner.normalize_dates(['fecha_venta'])
    print(f"       ✓ Fechas normalizadas")
    
    print("   2.3. Estandarizando texto...")
    cleaner.standardize_text_fields(['cliente', 'ciudad', 'color'])
    print(f"       ✓ Texto estandarizado")
    
    print("   2.4. Corrigiendo errores numéricos...")
    cleaner.fix_numerical_errors(['cantidad', 'precio_unitario', 'descuento'], method='median')
    print(f"       ✓ Errores numéricos corregidos")
    
    print("   2.5. Validando categorías...")
    cleaner.validate_categories({
        'talla': list(RopaConfig.TALLAS_VALIDAS.keys()),
        'color': RopaConfig.COLORES_VALIDOS
    })
    print(f"       ✓ Categorías validadas")
    
    print("   2.6. Manejando valores faltantes...")
    cleaner.handle_missing_values(threshold=0.5)
    print(f"       ✓ Valores faltantes manejados")
    
    print_subheader("3. RESULTADO FINAL")
    print(cleaner.get_cleaned_data())
    
    print_subheader("4. REPORTE DE LIMPIEZA")
    report = cleaner.get_cleaning_report()
    print(f"Filas iniciales: {report['initial_stats']['total_rows']}")
    print(f"Filas finales: {report['final_stats']['total_rows_final']}")
    print(f"Filas removidas: {report['final_stats']['rows_removed']}")
    print(f"Duplicados removidos: {report['duplicates_removed']}")
    
    return cleaner


def menu_principal():
    """Menú principal interactivo."""
    while True:
        print_header("DEMOSTRACIONES - MODELO DE LIMPIEZA DE DATOS PARA ROPA")
        print("""
    Selecciona una demostración:
    
    1. Limpieza Básica
    2. Normalización de Fechas
    3. Estandarización de Texto
    4. Corrección de Errores Numéricos
    5. Validación de Categorías
    6. Manejo de Valores Faltantes
    7. Limpieza Completa (Todos los pasos)
    8. Salir
        """)
        
        opcion = input("Ingresa tu opción (1-8): ").strip()
        
        try:
            if opcion == '1':
                demo_basica()
            elif opcion == '2':
                demo_normalizacion_fechas()
            elif opcion == '3':
                demo_estandarizacion_texto()
            elif opcion == '4':
                demo_errores_numericos()
            elif opcion == '5':
                demo_validacion_categorias()
            elif opcion == '6':
                demo_valores_faltantes()
            elif opcion == '7':
                demo_completa()
            elif opcion == '8':
                print("\n✓ ¡Gracias por usar el modelo! Hasta luego.\n")
                break
            else:
                print("\n Opción no válida. Intenta de nuevo.\n")
                continue
            
            input("\nPresiona Enter para continuar...")
        
        except KeyboardInterrupt:
            print("\n\n✓ Demostración interrumpida. Hasta luego.\n")
            break
        except Exception as e:
            print(f"\n Error: {e}\n")
            input("Presiona Enter para continuar...")


if __name__ == "__main__":
    try:
        menu_principal()
    except KeyboardInterrupt:
        print("\n\n✓ Programa finalizado.\n")
