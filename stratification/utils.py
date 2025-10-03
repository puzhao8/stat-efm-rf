import pandas as pd
import numpy as np

def add_index_column(df: pd.DataFrame, column_name: str = 'idx') -> pd.DataFrame:
    """
    Add an index column to a DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        column_name (str): Name of the index column to add
        
    Returns:
        pd.DataFrame: DataFrame with the new index column
    """
    df = df.copy()
 