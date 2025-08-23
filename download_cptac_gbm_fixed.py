#!/usr/bin/env python3
"""
CPTAC Glioblastoma Data Downloader - Fixed Version

This script downloads proteomic data for Glioblastoma Multiforme (GBM) from CPTAC
using the cptac Python package with the correct approach to extract DataFrames.

Usage:
    python download_cptac_gbm_fixed.py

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

def get_available_data_sources(gbm):
    """Get all available data sources in the GBM dataset"""
    print("Getting available data sources...")
    
    try:
        # Use list_data_sources method to get available data types and sources
        data_sources = gbm.list_data_sources()
        print(f"Available data sources: {data_sources}")
        
        # Save the data sources
        with open("raw/available_data_sources.json", "w") as f:
            json.dump(data_sources.to_dict(), f, indent=2)
        
        return data_sources
    except Exception as e:
        print(f"Error getting available data sources: {e}")
        return None

def extract_proteomics_data(gbm, source='bcm'):
    """Extract proteomics data from the GBM dataset"""
    print(f"Extracting proteomics data from source '{source}'...")
    
    try:
        # Get the proteomics data with specified source
        proteomics = gbm.get_proteomics(source=source)
        print(f"Proteomics data shape: {proteomics.shape}")
        
        # Save the proteomics data
        proteomics.to_csv("raw/proteomics_data.tsv", sep="\t")
        print("Proteomics data saved to raw/proteomics_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "proteomics",
            "source": source,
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
        print(f"Error extracting proteomics data from source '{source}': {e}")
        return None

def extract_clinical_data(gbm, source='mssm'):
    """Extract clinical data from the GBM dataset"""
    print(f"Extracting clinical data from source '{source}'...")
    
    try:
        # Get the clinical data with specified source
        clinical = gbm.get_clinical(source=source)
        print(f"Clinical data shape: {clinical.shape}")
        
        # Save the clinical data
        clinical.to_csv("raw/clinical_data.tsv", sep="\t")
        print("Clinical data saved to raw/clinical_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "clinical",
            "source": source,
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
        print(f"Error extracting clinical data from source '{source}': {e}")
        return None

def extract_phosphoproteomics_data(gbm, source='bcm'):
    """Extract phosphoproteomics data from the GBM dataset"""
    print(f"Extracting phosphoproteomics data from source '{source}'...")
    
    try:
        # Get the phosphoproteomics data with specified source
        phospho = gbm.get_phosphoproteomics(source=source)
        print(f"Phosphoproteomics data shape: {phospho.shape}")
        
        # Save the phosphoproteomics data
        phospho.to_csv("raw/phosphoproteomics_data.tsv", sep="\t")
        print("Phosphoproteomics data saved to raw/phosphoproteomics_data.tsv")
        
        # Get metadata
        metadata = {
            "data_type": "phosphoproteomics",
            "source": source,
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
        print(f"Error extracting phosphoproteomics data from source '{source}': {e}")
        return None

def main():
    """Main function to download CPTAC GBM data"""
    print("Starting CPTAC GBM data download with fixed script...")
    
    # Download the GBM data
    gbm = download_gbm_data()
    if gbm is None:
        print("Failed to download GBM data. Exiting.")
        return
    
    # Get available data sources
    data_sources = get_available_data_sources(gbm)
    
    # Extract proteomics data - try different sources if one fails
    proteomics = None
    for source in ['bcm', 'umich']:
        proteomics = extract_proteomics_data(gbm, source)
        if proteomics is not None:
            break
    
    # Extract clinical data
    clinical = extract_clinical_data(gbm, 'mssm')
    
    # Extract phosphoproteomics data - try different sources if one fails
    phospho = None
    for source in ['bcm', 'umich']:
        phospho = extract_phosphoproteomics_data(gbm, source)
        if phospho is not None:
            break
    
    print("CPTAC GBM data download complete.")

if __name__ == "__main__":
    main()
