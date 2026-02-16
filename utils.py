import pandas as pd
import streamlit as st
import os

@st.cache_data
def load_data(filepath):
    """
    Loads the loan default dataset from a CSV file.
    
    Args:
        filepath (str): The path to the CSV file.
        
    Returns:
        pd.DataFrame: The loaded dataset.
    """
    if not os.path.exists(filepath):
        st.error(f"File not found: {filepath}")
        return None
    
    try:
        data = pd.read_csv(filepath)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def preprocess_data(df):
    """
    Performs basic preprocessing on the dataset.
    
    Args:
        df (pd.DataFrame): The raw dataframe.
        
    Returns:
        pd.DataFrame: The preprocessed dataframe.
    """
    # Create a copy to avoid SettingWithCopyWarning
    df = df.copy()
    
    # Drop LoanID as it's not useful for analysis/modeling
    if 'LoanID' in df.columns:
        df = df.drop(columns=['LoanID'])
        
    # Ensure categorical columns are object type if not already
    categorical_cols = ['Education', 'EmploymentType', 'MaritalStatus', 'HasMortgage', 'HasDependents', 'LoanPurpose', 'HasCoSigner']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype('object')

    return df
