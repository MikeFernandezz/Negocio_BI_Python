"""
Suite de pruebas unitarias para el modelo de limpieza de datos.
"""

import unittest
import pandas as pd
import numpy as np
from data_cleaner import RopaDataCleaner


class TestRopaDataCleaner(unittest.TestCase):
    """Pruebas unitarias para RopaDataCleaner."""
    
    def setUp(self):
        """Configuración inicial para cada prueba."""
        self.data_simple = {
            'id': [1, 2, 3, 4, 5],
            'nombre': ['Juan', 'Maria', 'Carlos', 'Ana', 'Pedro'],
            'precio': [100, 150, 200, 250, 300],
            'fecha': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05']
        }
        self.df_simple = pd.DataFrame(self.data_simple)
    
    def test_initialization(self):
        """Prueba que el limpiador se inicializa correctamente."""
        cleaner = RopaDataCleaner(self.df_simple)
        self.assertEqual(len(cleaner.df), 5)
        self.assertEqual(len(cleaner.df.columns), 4)
    
    def test_remove_duplicates(self):
        """Prueba la eliminación de duplicados."""
        data = {
            'id': [1, 1, 2, 2, 3],
            'nombre': ['Juan', 'Juan', 'Maria', 'Maria', 'Carlos']
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.remove_duplicates()
        
        self.assertEqual(len(cleaner.df), 3)
        self.assertEqual(cleaner.cleaning_report['duplicates_removed'], 2)
    
    def test_remove_duplicates_subset(self):
        """Prueba eliminación de duplicados con subconjunto de columnas."""
        data = {
            'id': [1, 1, 2, 3],
            'nombre': ['Juan', 'Juan', 'Maria', 'Carlos'],
            'precio': [100, 100, 150, 200]
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.remove_duplicates(subset=['id'])
        
        self.assertEqual(len(cleaner.df), 3)
    
    def test_normalize_dates_iso(self):
        """Prueba normalización de fechas en formato ISO."""
        cleaner = RopaDataCleaner(self.df_simple)
        cleaner.normalize_dates(['fecha'])
        
        # Verifica que la conversión ocurrió
        self.assertIn('fecha', cleaner.cleaning_report['dates_normalized'])
    
    def test_normalize_dates_multiple_formats(self):
        """Prueba normalización de múltiples formatos de fecha."""
        data = {
            'fecha1': ['2024-01-15', '2024-02-20'],
            'fecha2': ['15/01/2024', '20/02/2024'],
            'fecha3': ['15-01-2024', '20-02-2024']
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.normalize_dates(['fecha1', 'fecha2', 'fecha3'])
        
        # Todas deberían ser convertidas a string en formato estándar
        self.assertIsNotNone(cleaner.df['fecha1'].iloc[0])
    
    def test_standardize_text_uppercase(self):
        """Prueba estandarización de texto en mayúsculas."""
        data = {'nombre': ['  JUAN PÉREZ  ', 'MARIA GARCIA']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.standardize_text_fields(['nombre'])
        
        # Verifica que se eliminaron espacios
        self.assertEqual(cleaner.df['nombre'].iloc[0], 'JUAN PÉREZ')
    
    def test_standardize_text_whitespace(self):
        """Prueba eliminación de espacios en blanco extra."""
        data = {'nombre': ['Juan    Maria', 'Carlos   Lopez']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.standardize_text_fields(['nombre'])
        
        # Verifica que espacios múltiples se redujeron
        self.assertNotIn('    ', cleaner.df['nombre'].iloc[0])
    
    def test_fix_numerical_missing_mean(self):
        """Prueba corrección de valores faltantes con media."""
        data = {'precio': [100, 150, None, 200, 250]}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.fix_numerical_errors(['precio'], method='mean')
        
        # Verifica que no hay valores nulos
        self.assertEqual(cleaner.df['precio'].isnull().sum(), 0)
    
    def test_fix_numerical_missing_median(self):
        """Prueba corrección de valores faltantes con mediana."""
        data = {'precio': [100, 150, None, 200, 250]}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.fix_numerical_errors(['precio'], method='median')
        
        # Verifica que no hay valores nulos
        self.assertEqual(cleaner.df['precio'].isnull().sum(), 0)
        # La mediana de [100, 150, 200, 250] es 175
        self.assertEqual(cleaner.df['precio'].iloc[2], 175.0)
    
    def test_fix_numerical_outliers(self):
        """Prueba detección y corrección de outliers."""
        data = {'precio': [25, 26, 24, 27, 25, 26, 25, 26, 27, 25,
                          26, 24, 25, 999, 1000, 26, 25, 27, 26, 25]}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.fix_numerical_errors(['precio'], method='mean')
        
        # Verifica que los outliers (999, 1000) fueron reemplazados
        self.assertLess(cleaner.df['precio'].max(), 50)
    
    def test_validate_categories_valid(self):
        """Prueba validación de categorías válidas."""
        data = {'talla': ['S', 'M', 'L', 'XL']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.validate_categories({
            'talla': ['S', 'M', 'L', 'XL', 'XXL']
        })
        
        # Todas las categorías son válidas
        self.assertEqual(len(cleaner.cleaning_report['invalid_categories']), 0)
    
    def test_validate_categories_invalid(self):
        """Prueba validación de categorías inválidas."""
        data = {'talla': ['S', 'M', 'XXXL', 'INVALID']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.validate_categories({
            'talla': ['S', 'M', 'L', 'XL', 'XXL']
        })
        
        # Hay categorías inválidas
        self.assertGreater(len(cleaner.cleaning_report['invalid_categories']), 0)
    
    def test_validate_categories_case_insensitive(self):
        """Prueba validación case-insensitive de categorías."""
        data = {'color': ['NEGRO', 'Blanco', 'AZUL']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.validate_categories({
            'color': ['negro', 'blanco', 'azul']
        })
        
        # Todas deberían ser válidas después de conversión
        self.assertEqual(len(cleaner.cleaning_report['invalid_categories']), 0)
    
    def test_handle_missing_values(self):
        """Prueba manejo de valores faltantes."""
        data = {
            'col1': [1, None, 3, 4, 5],
            'col2': ['a', 'b', None, 'd', 'e'],
            'col3': [None, None, None, None, None]
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.handle_missing_values(threshold=0.5)
        
        # col3 debería ser eliminada (100% faltantes)
        # col1 y col2 deberían ser completadas
        self.assertNotIn('col3', cleaner.df.columns)
        self.assertEqual(cleaner.df['col1'].isnull().sum(), 0)
        self.assertEqual(cleaner.df['col2'].isnull().sum(), 0)
    
    def test_get_initial_stats(self):
        """Prueba obtención de estadísticas iniciales."""
        cleaner = RopaDataCleaner(self.df_simple)
        stats = cleaner.get_initial_stats()
        
        self.assertEqual(stats['total_rows'], 5)
        self.assertEqual(stats['total_columns'], 4)
        self.assertIn('missing_values', stats)
        self.assertIn('memory_usage', stats)
    
    def test_get_cleaned_data(self):
        """Prueba obtención de datos limpios."""
        cleaner = RopaDataCleaner(self.df_simple)
        cleaned_df = cleaner.get_cleaned_data()
        
        self.assertIsInstance(cleaned_df, pd.DataFrame)
        self.assertEqual(len(cleaned_df), len(self.df_simple))
    
    def test_get_cleaning_report(self):
        """Prueba obtención del reporte de limpieza."""
        cleaner = RopaDataCleaner(self.df_simple)
        cleaner.remove_duplicates()
        report = cleaner.get_cleaning_report()
        
        self.assertIn('initial_stats', report)
        self.assertIn('duplicates_removed', report)
        self.assertIn('final_stats', report)
    
    def test_original_df_not_modified(self):
        """Prueba que el DataFrame original no se modifica."""
        cleaner = RopaDataCleaner(self.df_simple)
        original_len = len(cleaner.df_original)
        
        cleaner.remove_duplicates()
        cleaner.normalize_dates(['fecha'])
        
        self.assertEqual(len(cleaner.df_original), original_len)
    
    def test_multiple_operations_chain(self):
        """Prueba cadena de múltiples operaciones."""
        data = {
            'id': [1, 1, 2, 3],
            'nombre': ['  JUAN  ', 'JUAN', '  MARIA  ', 'CARLOS'],
            'fecha': ['2024-01-01', '2024-01-01', '15/01/2024', '2024-01-03'],
            'precio': [100, 100, None, 200]
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        
        # Ejecutar múltiples operaciones
        cleaner.remove_duplicates(subset=['nombre'])
        cleaner.standardize_text_fields(['nombre'])
        cleaner.normalize_dates(['fecha'])
        cleaner.fix_numerical_errors(['precio'], method='mean')
        
        # Verificar que todas operaron correctamente
        result = cleaner.get_cleaned_data()
        self.assertGreater(len(result), 0)
        self.assertEqual(result['precio'].isnull().sum(), 0)


class TestEdgeCases(unittest.TestCase):
    """Pruebas de casos extremos."""
    
    def test_empty_dataframe(self):
        """Prueba con DataFrame vacío."""
        df_empty = pd.DataFrame()
        cleaner = RopaDataCleaner(df_empty)
        self.assertEqual(len(cleaner.df), 0)
    
    def test_single_row(self):
        """Prueba con DataFrame de una fila."""
        data = {'id': [1], 'nombre': ['Juan']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        self.assertEqual(len(cleaner.df), 1)
    
    def test_all_nulls(self):
        """Prueba con columna de todos nulos."""
        data = {
            'col1': [None, None, None],
            'col2': [1, 2, 3]
        }
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.handle_missing_values(threshold=0.5)
        
        # col1 debería ser eliminada
        self.assertNotIn('col1', cleaner.df.columns)
    
    def test_special_characters(self):
        """Prueba con caracteres especiales latinoamericanos."""
        data = {'nombre': ['María José', 'Juan Andrés', 'Inés Carolina']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.standardize_text_fields(['nombre'])
        
        # Debe preservar caracteres acentuados
        self.assertIn('í', cleaner.df['nombre'].values)
    
    def test_unicode_characters(self):
        """Prueba con caracteres unicode."""
        data = {'ciudad': ['São Paulo', 'Côte d\'Ivoire', 'Ñoño']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.standardize_text_fields(['ciudad'])
        
        self.assertGreater(len(cleaner.df), 0)


class TestDataTypes(unittest.TestCase):
    """Pruebas de conversión de tipos de datos."""
    
    def test_string_to_numeric(self):
        """Prueba conversión de string a numérico."""
        data = {'precio': ['100', '150', '200']}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        cleaner.fix_numerical_errors(['precio'])
        
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaner.df['precio']))
    
    def test_numeric_to_date(self):
        """Prueba conversión de numérico a fecha."""
        data = {'fecha': [20240101, 20240102, 20240103]}
        df = pd.DataFrame(data)
        cleaner = RopaDataCleaner(df)
        # Las fechas numéricas se convierten a string
        cleaner.normalize_dates(['fecha'])
        
        self.assertIsNotNone(cleaner.df['fecha'].iloc[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
