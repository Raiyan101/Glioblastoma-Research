#!/usr/bin/env python3
"""
CPTAC Glioblastoma Data Downloader - Modified Version

This script downloads proteomic data for Glioblastoma Multiforme (GBM) from CPTAC
using the cptac Python package. It retrieves proteomic data and clinical information
for GBM patients, handling generator objects correctly.

Usage:
    python download_cptac_gbm_modified.py

Output:
    - proteomics_data.tsv: Proteomic expression data
    - clinical_data.tsv: Clinical data
    - metadata.json: Metadata about the downloaded files
"""

import os
import json
import pandas as pd
from datetime import datetime

# Create output directories if they don't exist
os.makedirs("raw", exist_ok=True)
os.makedirs("processed", exist_ok=True)

def download_gbm_data():
    """Download GBM data from CPTAC"""
    import cptac
    
    print("Downloading GBM data from CPTAC...")
    
    # Get the GBM dataset
    try:
        gbm = cptac.Gbm()
        print("GBM dataset downloaded successfully")
        return gbm
    except Exception as e:
        print(f"Error downloading GBM dataset: {e}")
        return None

def extract_proteomics_data(gbm):
    """Extract proteomics data from the GBM dataset"""
    print("Extracting proteomics data...")
    
    try:
        # Get the proteomics data (returns a generator)
        proteomics_generator = gbm.get_proteomics()
        
        # Convert generator to DataFrame
        proteomics = pd.DataFrame(proteomics_generator)
        print(f"Proteomics data shape: {proteomics.shape}")
        
        # Save the proteomics data
        proteomics.to_csv("raw/proteomics_data.tsv", sep="\t")
        print("Proteomics data saved to raw/proteomics_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "proteomics",
            "shape": proteomics.shape,
            "columns": list(proteomics.columns),
            "index": list(proteomics.index),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save metadata
        with open("raw/proteomics_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        return proteomics
    except Exception as e:
        print(f"Error extracting proteomics data: {e}")
        # Try alternative approach
        try:
            print("Trying alternative approach for proteomics data...")
            # Get available data types
            available_data = dir(gbm)
            print(f"Available methods: {[m for m in available_data if not m.startswith('_')]}")
            
            # Try get_proteomics with to_df parameter if available
            if hasattr(gbm, 'get_proteomics'):
                proteomics_data = gbm.get_proteomics()
                # Try to convert the first few items to see the structure
                sample_data = []
                for i, item in enumerate(proteomics_data):
                    if i < 5:  # Just get a few samples
                        sample_data.append(item)
                    else:
                        break
                print(f"Sample proteomics data: {sample_data[:2]}")
                
                # Try to manually construct DataFrame if possible
                if sample_data:
                    print("Attempting to manually construct DataFrame...")
                    # This will depend on the actual structure returned
        except Exception as nested_e:
            print(f"Alternative approach also failed: {nested_e}")
        return None

def extract_clinical_data(gbm):
    """Extract clinical data from the GBM dataset"""
    print("Extracting clinical data...")
    
    try:
        # Get the clinical data (returns a generator)
        clinical_generator = gbm.get_clinical()
        
        # Convert generator to DataFrame
        clinical = pd.DataFrame(clinical_generator)
        print(f"Clinical data shape: {clinical.shape}")
        
        # Save the clinical data
        clinical.to_csv("raw/clinical_data.tsv", sep="\t")
        print("Clinical data saved to raw/clinical_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "clinical",
            "shape": clinical.shape,
            "columns": list(clinical.columns),
            "index": list(clinical.index),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save metadata
        with open("raw/clinical_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        return clinical
    except Exception as e:
        print(f"Error extracting clinical data: {e}")
        # Try alternative approach
        try:
            print("Trying alternative approach for clinical data...")
            # Try to get a sample of the generator to understand its structure
            clinical_data = gbm.get_clinical()
            sample_data = []
            for i, item in enumerate(clinical_data):
                if i < 5:  # Just get a few samples
                    sample_data.append(item)
                else:
                    break
            print(f"Sample clinical data: {sample_data[:2]}")
        except Exception as nested_e:
            print(f"Alternative approach also failed: {nested_e}")
        return None

def extract_phosphoproteomics_data(gbm):
    """Extract phosphoproteomics data from the GBM dataset"""
    print("Extracting phosphoproteomics data...")
    
    try:
        # Get the phosphoproteomics data (returns a generator)
        phospho_generator = gbm.get_phosphoproteomics()
        
        # Convert generator to DataFrame
        phospho = pd.DataFrame(phospho_generator)
        print(f"Phosphoproteomics data shape: {phospho.shape}")
        
        # Save the phosphoproteomics data
        phospho.to_csv("raw/phosphoproteomics_data.tsv", sep="\t")
        print("Phosphoproteomics data saved to raw/phosphoproteomics_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "phosphoproteomics",
            "shape": phospho.shape,
            "columns": list(phospho.columns),
            "index": list(phospho.index),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save metadata
        with open("raw/phosphoproteomics_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        return phospho
    except Exception as e:
        print(f"Error extracting phosphoproteomics data: {e}")
        # Try alternative approach
        try:
            print("Trying alternative approach for phosphoproteomics data...")
            # Try to get a sample of the generator to understand its structure
            phospho_data = gbm.get_phosphoproteomics()
            sample_data = []
            for i, item in enumerate(phospho_data):
                if i < 5:  # Just get a few samples
                    sample_data.append(item)
                else:
                    break
            print(f"Sample phosphoproteomics data: {sample_data[:2]}")
        except Exception as nested_e:
            print(f"Alternative approach also failed: {nested_e}")
        return None

def get_available_data_types(gbm):
    """Get all available data types in the GBM dataset"""
    print("Getting available data types...")
    
    try:
        # Instead of using list_data() which doesn't exist, use dir() to list methods
        methods = [method for method in dir(gbm) if not method.startswith('_') and callable(getattr(gbm, method))]
        data_types = [method for method in methods if method.startswith('get_')]
        
        print(f"Available data types: {data_types}")
        
        # Save the data types
        with open("raw/available_data_types.json", "w") as f:
            json.dump(data_types, f, indent=2)
        
        return data_types
    except Exception as e:
        print(f"Error getting available data types: {e}")
        return None

def main():
    """Main function to download CPTAC GBM data"""
    print("Starting CPTAC GBM data download with modified script...")
    
    # Download the GBM data
    gbm = download_gbm_data()
    if gbm is None:
        print("Failed to download GBM data. Exiting.")
        return
    
    # Get available data types
    data_types = get_available_data_types(gbm)
    
    # Extract proteomics data
    proteomics = extract_proteomics_data(gbm)
    
    # Extract clinical data
    clinical = extract_clinical_data(gbm)
    
    # Extract phosphoproteomics data
    phospho = extract_phosphoproteomics_data(gbm)
    
    print("CPTAC GBM data download complete.")

if __name__ == "__main__":
    main()
