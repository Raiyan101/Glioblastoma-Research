#!/usr/bin/env python3
"""
CPTAC Glioblastoma Data Downloader - List and Extract Version

This script demonstrates how to list available data types in the CPTAC GBM dataset
and extract a small sample of data to understand its structure.

Usage:
    python list_cptac_data.py

Output:
    - Prints available data types and sample data structure
"""

import os
import json
import pandas as pd
from datetime import datetime

def explore_cptac_gbm():
    """Explore the CPTAC GBM dataset structure"""
    import cptac
    
    print("Loading CPTAC GBM dataset...")
    gbm = cptac.Gbm()
    
    # List available methods
    methods = [method for method in dir(gbm) if not method.startswith('_')]
    print("\nAvailable methods:")
    for method in methods:
        print(f"- {method}")
    
    # List get methods specifically
    get_methods = [method for method in methods if method.startswith('get_')]
    print("\nAvailable data types (get methods):")
    for method in get_methods:
        print(f"- {method}")
    
    # Try get_data_list method if available
    if 'get_data_list' in get_methods:
        print("\nUsing get_data_list method:")
        try:
            data_list = gbm.get_data_list()
            print(f"Data list: {data_list}")
        except Exception as e:
            print(f"Error with get_data_list: {e}")
    
    # Try to get a small sample of proteomics data
    print("\nTrying to get proteomics data sample:")
    try:
        proteomics_gen = gbm.get_proteomics()
        print("Converting generator to list...")
        
        # Try to get first few items from generator
        proteomics_sample = []
        for i, item in enumerate(proteomics_gen):
            if i < 5:
                proteomics_sample.append(item)
            else:
                break
        
        print(f"Sample structure (first item): {type(proteomics_sample[0])}")
        print(f"Sample data (first item): {proteomics_sample[0]}")
        
        # If the first item is a tuple, try to understand its structure
        if isinstance(proteomics_sample[0], tuple):
            print(f"Tuple length: {len(proteomics_sample[0])}")
            for i, element in enumerate(proteomics_sample[0]):
                print(f"Element {i} type: {type(element)}")
                if isinstance(element, (pd.DataFrame, pd.Series)):
                    print(f"DataFrame/Series shape: {element.shape}")
                    print(f"First few rows:\n{element.head()}")
    except Exception as e:
        print(f"Error with proteomics sample: {e}")
    
    # Try to get a small sample of clinical data
    print("\nTrying to get clinical data sample:")
    try:
        clinical_gen = gbm.get_clinical()
        print("Converting generator to list...")
        
        # Try to get first few items from generator
        clinical_sample = []
        for i, item in enumerate(clinical_gen):
            if i < 5:
                clinical_sample.append(item)
            else:
                break
        
        print(f"Sample structure (first item): {type(clinical_sample[0])}")
        print(f"Sample data (first item): {clinical_sample[0]}")
    except Exception as e:
        print(f"Error with clinical sample: {e}")
    
    # Check if there's a specific method to get data as DataFrame
    print("\nChecking for DataFrame conversion methods:")
    if hasattr(gbm, 'get_dataframe'):
        try:
            print("Trying get_dataframe method...")
            # Try with proteomics
            df = gbm.get_dataframe('proteomics')
            print(f"Proteomics DataFrame shape: {df.shape}")
            print(f"First few rows:\n{df.head()}")
        except Exception as e:
            print(f"Error with get_dataframe: {e}")

if __name__ == "__main__":
    explore_cptac_gbm()
