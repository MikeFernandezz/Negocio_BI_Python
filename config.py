from dataclasses import dataclass
from typing import List, Dict, Optional

# Configuración para limpieza y validación de datos de ropa
@dataclass
class RopaConfig:
    
    TALLAS_VALIDAS = {
        'XS': 'Extra Pequeño',
        'S': 'Pequeño',
        'M': 'Mediano',
        'L': 'Grande',
        'XL': 'Extra Grande',
        'UNI': 'Talla Única',
    }
    
    COLORES_VALIDOS = [
        'negro', 'blanco', 'azul', 'rojo', 'verde', 'amarillo',
        'rosa', 'gris', 'café', 'morado', 'naranja', 'beige',
        'turquesa', 'índigo', 'burdeos', 'plata', 'oro', 'marrón'
    ]
    
    GENEROS_VALIDOS = [
        'mujer', 'hombre', 'unisex', 'niño', 'niña', 'bebé'
    ]
    
    CATEGORIAS_VALIDAS = [
        'camisetas', 'pantalones', 'vestidos', 'chamarras', 'abrigos',
        'blusas', 'faldas', 'shorts', 'zapatos', 'accesorios',
        'ropa interior', 'calcetines', 'suéteres',
        'blazers', 'pijamas', 'deportiva', 'ropa deportiva'
    ]
    
    METODOS_PAGO_VALIDOS = [
        'efectivo', 'tarjeta débito', 'tarjeta crédito',
    ]
    
    PAISES_DISPONIBLES = [
        'mexico', 'estados unidos', 'guatemala'
    ]
    
    MONEDAS_LATINO = {
        'USD': 'Dólar Estadounidense',
        'EUR': 'Euro',
        'MXN': 'Peso Mexicano',
        'GTQ': 'Quetzal Guatemalteco'
    }
    
    RANGOS_PRECIOS = {
        'camisetas': (50, 300),
        'pantalones': (200, 500),
        'vestidos': (80, 550),
        'chamarras': (350, 1200),
        'zapatos': (200, 550),
        'accesorios': (30, 300),
        'ropa interior': (70, 300)
    }
    
    CAMPOS_TEXTO_ESTANDAR = [
        'cliente', 'vendedor', 'tienda', 'categoria', 'color',
        'marca', 'descripcion', 'ciudad', 'pais'
    ]
    
    CAMPOS_FECHA = [
        'fecha_venta', 'fecha_entrada', 'fecha_salida', 'fecha_inventario',
        'fecha_pedido', 'fecha_entrega', 'fecha_devolucion'
    ]
    
    CAMPOS_NUMERICOS = [
        'cantidad', 'precio_unitario', 'total', 'descuento',
        'impuesto', 'stock', 'cantidad_vendida'
    ]
    
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Umbrales y parámetros para validación de calidad 
@dataclass
class DataQualityThresholds:    
    max_missing_proportion = 0.5
    max_duplicate_proportion = 0.1
    outlier_std_multiplier = 3
    max_text_length = 255
    min_name_length = 2

# Pipeline de limpieza
class CleaningPipeline:
    @staticmethod
    def get_standard_pipeline() -> List[Dict]:
        """ 
          Returns:
            Lista de operaciones en orden recomendado
        """
        return [
            {
                'nombre': 'Eliminar duplicados',
                'metodo': 'remove_duplicates',
                'parametros': {'keep': 'first'}
            },
            {
                'nombre': 'Normalizar fechas',
                'metodo': 'normalize_dates',
                'parametros': {'date_columns': RopaConfig.CAMPOS_FECHA}
            },
            {
                'nombre': 'Estandarizar texto',
                'metodo': 'standardize_text_fields',
                'parametros': {'text_columns': RopaConfig.CAMPOS_TEXTO_ESTANDAR}
            },
            {
                'nombre': 'Corregir errores numéricos',
                'metodo': 'fix_numerical_errors',
                'parametros': {'numeric_columns': RopaConfig.CAMPOS_NUMERICOS, 'method': 'median'}
            },
            {
                'nombre': 'Validar categorías',
                'metodo': 'validate_categories',
                'parametros': {
                    'category_columns': {
                        'talla': list(RopaConfig.TALLAS_VALIDAS.keys()),
                        'color': RopaConfig.COLORES_VALIDOS,
                        'genero': RopaConfig.GENEROS_VALIDOS,
                        'categoria': RopaConfig.CATEGORIAS_VALIDAS
                    }
                }
            },
            {
                'nombre': 'Manejar valores faltantes',
                'metodo': 'handle_missing_values',
                'parametros': {'threshold': DataQualityThresholds.max_missing_proportion}
            }
        ]

# Patrones comunes para corrección de texto
PATRONES_CORRECCION = {
    # Variaciones de tallas
    'tallas': {
        r'extra[\s-_]?peque[n|ño]o|xs': 'XS',
        r'peque[n|ño]o|s': 'S',
        r'mediano|m': 'M',
        r'grande|l': 'L',
        r'extra[\s-_]?grande|xl': 'XL',
        r'talla[\s-_]?u[n|ña]ica|uni': 'UNI'
    },
    # Variaciones de colores
    'colores': {
        r'caf[e|é]': 'café',
        r'turquesa': 'turquesa',
        r'gris|gri': 'gris',
        r'blanco|blco': 'blanco'
    },
    # Variaciones de categorias
    'categorias': {
        r'camisetas|camisas': 'camisetas',
        r'pantalones|jeans': 'pantalones',
        r'vestidos|faldas': 'vestidos',
        r'chamarras|chaquetas': 'chamarras',
        r'zapatos|calzado': 'zapatos',
        r'accesorios|complementos': 'accesorios'
    }
}


if __name__ == "__main__":
    print("Configuración de Limpieza de Datos para Ropa")
    print("=" * 60)
    print(f"\nTallas válidas: {list(RopaConfig.TALLAS_VALIDAS.keys())}")
    print(f"\nColores válidos: {', '.join(RopaConfig.COLORES_VALIDOS)}")
    print(f"\nCategorías válidas: {', '.join(RopaConfig.CATEGORIAS_VALIDAS)}")
    print(f"\nMonedas soportadas: {', '.join(RopaConfig.MONEDAS_LATINO.keys())}")
    print(f"\nPaíses latinoamericanos: {len(RopaConfig.PAISES_LATINOAMERICANOS)} países")
    print(f"\nPaíses disponibles: {len(RopaConfig.PAISES_DISPONIBLES)} países")
