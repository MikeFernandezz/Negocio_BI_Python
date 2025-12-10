import pandas as pd
import numpy as np
from datetime import datetime
import re
from typing import Tuple, List, Dict, Optional
import logging
from config import RopaConfig, DataQualityThresholds, CleaningPipeline, PATRONES_CORRECCION

# Configurar logging usando valores de config
logging.basicConfig(
    level=getattr(logging, RopaConfig.LOG_LEVEL),
    format=RopaConfig.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class RopaDataCleaner:
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df_original = df.copy()
        self.cleaning_report = {}
        logger.info(f"Datos cargados: {len(self.df)} filas, {len(self.df.columns)} columnas")
    
    def get_initial_stats(self) -> Dict:
        stats = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'missing_values': self.df.isnull().sum().to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        self.cleaning_report['initial_stats'] = stats
        logger.info(f"Estadísticas iniciales calculadas")
        return stats
    
    def remove_duplicates(self, subset: Optional[List[str]] = None, 
                         keep: str = 'first') -> pd.DataFrame:
        duplicates_before = len(self.df)
        self.df = self.df.drop_duplicates(subset=subset, keep=keep)
        duplicates_removed = duplicates_before - len(self.df)
        
        self.cleaning_report['duplicates_removed'] = duplicates_removed
        logger.info(f"Duplicados eliminados: {duplicates_removed}")
        
        return self.df
    
    def normalize_dates(self, date_columns: List[str], 
                       output_format: str = '%Y-%m-%d') -> pd.DataFrame:
        date_formats = [
            '%Y-%m-%d', '%d-%m-%Y', '%m-%d-%Y',
            '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d',
            '%d.%m.%Y', '%d-%b-%Y', '%d/%m/%y',
            '%Y-%m-%d %H:%M:%S', '%d-%m-%Y %H:%M:%S'
        ]
        
        for col in date_columns:
            if col not in self.df.columns:
                logger.warning(f"Columna {col} no encontrada")
                continue
            
            converted = False
            for fmt in date_formats:
                try:
                    self.df[col] = pd.to_datetime(self.df[col], format=fmt)
                    converted = True
                    logger.info(f"Columna {col} convertida con formato {fmt}")
                    break
                except (ValueError, TypeError):
                    continue
            
            if not converted:
                try:
                    self.df[col] = pd.to_datetime(self.df[col], infer_datetime_format=True)
                    logger.info(f"Columna {col} convertida automáticamente")
                except Exception as e:
                    logger.warning(f"No se pudo convertir {col}: {e}")
            
            # Formatear a string si es necesario
            if pd.api.types.is_datetime64_any_dtype(self.df[col]):
                self.df[col] = self.df[col].dt.strftime(output_format)
        
        self.cleaning_report['dates_normalized'] = date_columns
        return self.df
    
    def standardize_text_fields(self, text_columns: List[str]) -> pd.DataFrame:
        for col in text_columns:
            if col not in self.df.columns:
                logger.warning(f"Columna {col} no encontrada")
                continue
            
            # Convertir a string
            self.df[col] = self.df[col].astype(str)
            
            # Remover espacios en blanco extra
            self.df[col] = self.df[col].str.strip()
            
            # Remover espacios múltiples internos
            self.df[col] = self.df[col].str.replace(r'\s+', ' ', regex=True)
            
            # Remover caracteres especiales problemáticos
            self.df[col] = self.df[col].str.replace(r'[^\w\s\-áéíóúñ]', '', regex=True)
            
            logger.info(f"Columna {col} estandarizada")
        
        self.cleaning_report['text_standardized'] = text_columns
        return self.df
    
    def fix_numerical_errors(self, numeric_columns: List[str], method: str = 'mean') -> pd.DataFrame:
        for col in numeric_columns:
            if col not in self.df.columns:
                logger.warning(f"Columna {col} no encontrada")
                continue
            
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            
            missing_count = self.df[col].isnull().sum()
            if missing_count > 0:
                if method == 'mean':
                    fill_value = self.df[col].mean()
                elif method == 'median':
                    fill_value = self.df[col].median()
                elif method == 'forward_fill':
                    self.df[col] = self.df[col].fillna(method='ffill')
                    continue
                else:
                    fill_value = 0
                
                self.df[col] = self.df[col].fillna(fill_value)
                logger.info(f"Columna {col}: {missing_count} valores corregidos")
            
            mean = self.df[col].mean()
            std = self.df[col].std()
            std_mult = DataQualityThresholds.outlier_std_multiplier
            outliers = (self.df[col] > mean + std_mult*std) | (self.df[col] < mean - std_mult*std)
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                self.df.loc[outliers, col] = self.df[col].median()
                logger.info(f"Columna {col}: {outlier_count} outliers corregidos")
        
        self.cleaning_report['numerical_errors_fixed'] = numeric_columns
        return self.df
    
    def validate_categories(self, category_columns: Dict[str, List[str]]) -> pd.DataFrame:
        invalid_rows = []
        
        for col, valid_values in category_columns.items():
            if col not in self.df.columns:
                logger.warning(f"Columna {col} no encontrada")
                continue
            
            self.df[col] = self.df[col].astype(str).str.lower().str.strip()
            
            invalid_mask = ~self.df[col].isin([v.lower() for v in valid_values])
            invalid_count = invalid_mask.sum()
            
            if invalid_count > 0:
                invalid_rows.append({
                    'column': col,
                    'invalid_count': invalid_count,
                    'invalid_values': self.df.loc[invalid_mask, col].unique().tolist()
                })
                logger.warning(f"Columna {col}: {invalid_count} valores inválidos")
                
                most_common = self.df.loc[~invalid_mask, col].mode()[0] if (~invalid_mask).any() else valid_values[0].lower()
                self.df.loc[invalid_mask, col] = most_common
        
        self.cleaning_report['invalid_categories'] = invalid_rows
        return self.df
    
    def handle_missing_values(self, threshold: float = None) -> pd.DataFrame:
        if threshold is None:
            threshold = DataQualityThresholds.max_missing_proportion

        missing_prop = self.df.isnull().sum() / len(self.df)
        cols_to_drop = missing_prop[missing_prop > threshold].index.tolist()
        
        if cols_to_drop:
            self.df = self.df.drop(columns=cols_to_drop)
            logger.info(f"Columnas eliminadas por exceso de valores faltantes: {cols_to_drop}")
        
        for col in self.df.columns:
            if self.df[col].isnull().sum() > 0:
                if self.df[col].dtype == 'object':
                    self.df[col] = self.df[col].fillna('Sin especificar')
                else:
                    self.df[col] = self.df[col].fillna(self.df[col].median())
        
        self.cleaning_report['missing_values_handled'] = cols_to_drop
        return self.df
    
    def get_cleaning_report(self) -> Dict:
        final_stats = {
            'total_rows_final': len(self.df),
            'total_columns_final': len(self.df.columns),
            'rows_removed': len(self.df_original) - len(self.df),
            'columns_removed': len(self.df_original.columns) - len(self.df.columns)
        }
        self.cleaning_report['final_stats'] = final_stats
        return self.cleaning_report
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """
        Obtener los datos limpios.
        
        Returns:
            DataFrame limpio
        """
        return self.df
    
    def export_to_csv(self, filename: str) -> None:
        """
        Exportar datos limpios a CSV.
        
        Args:
            filename: Nombre del archivo de salida
        """
        self.df.to_csv(filename, index=False, encoding='utf-8')
        logger.info(f"Datos exportados a {filename}")
    
    def export_to_excel(self, filename: str) -> None:
        """
        Exportar datos limpios a Excel.
        
        Args:
            filename: Nombre del archivo de salida
        """
        self.df.to_excel(filename, index=False)
        logger.info(f"Datos exportados a {filename}")
    
    def validate_prices_by_category(self) -> pd.DataFrame:
        """
        Validar que los precios estén dentro de rangos razonables por categoría.
        Usa los rangos definidos en RopaConfig.RANGOS_PRECIOS
        
        Returns:
            DataFrame con precios validados
        """
        if 'categoria' not in self.df.columns or 'precio_unitario' not in self.df.columns:
            logger.warning("Columnas 'categoria' o 'precio_unitario' no encontradas")
            return self.df
        
        invalid_prices = []
        
        for categoria, (min_price, max_price) in RopaConfig.RANGOS_PRECIOS.items():
            mask = self.df['categoria'].str.lower() == categoria.lower()
            if mask.any():
                # Identificar precios fuera de rango
                out_of_range = mask & ((self.df['precio_unitario'] < min_price) | 
                                      (self.df['precio_unitario'] > max_price))
                
                if out_of_range.any():
                    count = out_of_range.sum()
                    invalid_prices.append({
                        'categoria': categoria,
                        'count': count,
                        'rango_valido': f"{min_price}-{max_price}"
                    })
                    
                    # Corregir precios: usar la mediana de precios válidos en esa categoría
                    valid_prices = self.df.loc[mask & ~out_of_range, 'precio_unitario']
                    if len(valid_prices) > 0:
                        median_price = valid_prices.median()
                        self.df.loc[out_of_range, 'precio_unitario'] = median_price
                        logger.info(f"Categoría '{categoria}': {count} precios corregidos a {median_price}")
        
        self.cleaning_report['invalid_prices'] = invalid_prices
        return self.df
    
    def validate_currencies(self) -> pd.DataFrame:
        """
        Validar que las monedas sean válidas según RopaConfig.MONEDAS_LATINO
        
        Returns:
            DataFrame con monedas validadas
        """
        if 'moneda' not in self.df.columns:
            logger.warning("Columna 'moneda' no encontrada")
            return self.df
        
        valid_currencies = list(RopaConfig.MONEDAS_LATINO.keys())
        self.df['moneda'] = self.df['moneda'].str.upper()
        
        invalid_mask = ~self.df['moneda'].isin(valid_currencies)
        invalid_count = invalid_mask.sum()
        
        if invalid_count > 0:
            logger.warning(f"{invalid_count} monedas inválidas detectadas")
            # Reemplazar con moneda más común
            most_common = self.df.loc[~invalid_mask, 'moneda'].mode()[0] if (~invalid_mask).any() else 'MXN'
            self.df.loc[invalid_mask, 'moneda'] = most_common
            logger.info(f"Monedas inválidas reemplazadas por {most_common}")
        
        self.cleaning_report['currencies_validated'] = {
            'invalid_count': invalid_count,
            'valid_currencies': valid_currencies
        }
        return self.df
    
    def apply_standard_pipeline(self) -> pd.DataFrame:
        """
        Aplicar el pipeline de limpieza estándar definido en CleaningPipeline.
        
        Returns:
            DataFrame completamente limpio
        """
        pipeline = CleaningPipeline.get_standard_pipeline()
        
        logger.info("Iniciando pipeline de limpieza estándar")
        
        for step in pipeline:
            nombre = step['nombre']
            metodo = step['metodo']
            parametros = step['parametros']
            
            logger.info(f"Ejecutando: {nombre}")
            
            if hasattr(self, metodo):
                method = getattr(self, metodo)
                try:
                    method(**parametros)
                    logger.info(f"✓ {nombre} completado")
                except Exception as e:
                    logger.error(f"✗ Error en {nombre}: {e}")
            else:
                logger.warning(f"Método {metodo} no encontrado")
        
        # Validaciones adicionales
        self.validate_prices_by_category()
        if 'moneda' in self.df.columns:
            self.validate_currencies()
        
        logger.info("Pipeline de limpieza completado")
        return self.df


def create_sample_data() -> pd.DataFrame:
    """
    Crear datos de muestra para pruebas usando valores de config.
    
    Returns:
        DataFrame con datos de muestra
    """
    tallas = list(RopaConfig.TALLAS_VALIDAS.keys())
    colores = RopaConfig.COLORES_VALIDOS[:5]
    categorias = RopaConfig.CATEGORIAS_VALIDAS[:5]
    generos = RopaConfig.GENEROS_VALIDOS[:3]
    paises = RopaConfig.PAISES_DISPONIBLES
    
    data = {
        'id_venta': [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'fecha_venta': ['2024-01-15', '2024-02-20', '2024-02-20', '15/03/2024', 
                       '2024-04-10', '10-05-2024', '2024-06-12', '2024-07-18', 
                       '2024-08-25', '25/09/2024', '2024-10-10'],
        'cliente': ['  Juan Pérez  ', 'maria garcia', 'maria garcia', 'CARLOS LOPEZ',
                   'ana martinez', 'pedro rodriguez', 'Laura Fernández', 'Jorge Sánchez',
                   'Rosa López', 'Diego Martínez', 'Sofia Ramirez'],
        'talla': ['M', 'L', 'L', 'S', 'XL', 'M', 'L', 'XL', 'XS', 'M', 'UNI'],
        'color': [colores[0], colores[1].upper(), colores[1], colores[2], colores[3], 
                 colores[0].upper(), colores[4], colores[2], colores[3].title(), colores[0], colores[1]],
        'categoria': [categorias[0], categorias[1], categorias[1], categorias[2], categorias[0],
                     categorias[3], categorias[4], categorias[0], categorias[1], categorias[2], categorias[0]],
        'genero': [generos[0], generos[1], generos[1], generos[2], generos[0],
                  generos[1], generos[0], generos[2], generos[0], generos[1], generos[2]],
        'pais': [paises[0], paises[1], paises[1], paises[2], paises[0],
                paises[1], paises[2], paises[0], paises[1], paises[0], paises[2]],
        'cantidad': [2, 1, 1, 3, -1, 2, 1, 4, 2, 1, 3],
        'precio_unitario': [150.00, 250.00, 250.00, 100.00, None, 200.00, 180.00, 220.00, 300.00, 170.00, 190.00],
        'moneda': ['MXN', 'USD', 'USD', 'GTQ', 'MXN', 'USD', 'GTQ', 'MXN', 'USD', 'MXN', 'GTQ']
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Crear datos de muestra
    df_sample = create_sample_data()
    print("=" * 80)
    print("DEMOSTRACIÓN DE LIMPIEZA DE DATOS - EMPRESA DE ROPA LATINOAMERICANA")
    print("=" * 80)
    print("\nDatos originales:")
    print(df_sample)
    print(f"\nShape: {df_sample.shape}")
    print("\n" + "=" * 80 + "\n")
    
    # Inicializar el limpiador
    cleaner = RopaDataCleaner(df_sample)
    
    # Obtener estadísticas iniciales
    print("ESTADÍSTICAS INICIALES:")
    print("-" * 80)
    initial_stats = cleaner.get_initial_stats()
    print(f"Total de filas: {initial_stats['total_rows']}")
    print(f"Total de columnas: {initial_stats['total_columns']}")
    print(f"Uso de memoria: {initial_stats['memory_usage']:.2f} MB")
    print("\n" + "=" * 80 + "\n")
    
    # Opción 1: Aplicar pipeline estándar (RECOMENDADO)
    print("APLICANDO PIPELINE DE LIMPIEZA ESTÁNDAR...")
    print("-" * 80)
    cleaner.apply_standard_pipeline()
    
    # Opción 2: Limpieza manual paso a paso (comentado)
    """
    cleaner.remove_duplicates()
    cleaner.normalize_dates(RopaConfig.CAMPOS_FECHA)
    cleaner.standardize_text_fields(RopaConfig.CAMPOS_TEXTO_ESTANDAR)
    cleaner.fix_numerical_errors(RopaConfig.CAMPOS_NUMERICOS, method='median')
    cleaner.validate_categories({
        'talla': list(RopaConfig.TALLAS_VALIDAS.keys()),
        'color': RopaConfig.COLORES_VALIDOS,
        'categoria': RopaConfig.CATEGORIAS_VALIDAS,
        'genero': RopaConfig.GENEROS_VALIDOS,
        'pais': RopaConfig.PAISES_DISPONIBLES
    })
    cleaner.handle_missing_values()
    cleaner.validate_prices_by_category()
    cleaner.validate_currencies()
    """
    
    print("\n" + "=" * 80 + "\n")
    
    # Datos limpios
    print("DATOS DESPUÉS DE LA LIMPIEZA:")
    print("-" * 80)
    cleaned_data = cleaner.get_cleaned_data()
    print(cleaned_data)
    print(f"\nShape: {cleaned_data.shape}")
    print("\n" + "=" * 80 + "\n")
    
    # Reporte de limpieza
    print("REPORTE DETALLADO DE LIMPIEZA:")
    print("-" * 80)
    import json
    report = cleaner.get_cleaning_report()
    print(json.dumps(report, indent=2, default=str, ensure_ascii=False))
    print("\n" + "=" * 80 + "\n")
    
    # Exportar datos
    print("EXPORTANDO DATOS LIMPIOS...")
    print("-" * 80)
    cleaner.export_to_csv('datos_limpios.csv')
    print("✓ Datos exportados exitosamente a 'datos_limpios.csv'")
    print("\n" + "=" * 80)
    print("LIMPIEZA COMPLETADA EXITOSAMENTE")
    print("=" * 80)
