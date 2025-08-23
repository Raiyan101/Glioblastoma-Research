#!/usr/bin/env python3
"""
CPTAC Glioblastoma Data Downloader

This script downloads proteomic data for Glioblastoma Multiforme (GBM) from CPTAC
using the cptac Python package. It retrieves proteomic data and clinical information
for GBM patients.

Usage:
    python download_cptac_gbm.py

Output:
    - proteomics_data.tsv: Proteomic expression data
    - clinical_data.tsv: Clinical data
    - metadata.json: Metadata about the downloaded files
"""

import utils.http_session
import utils.transport
import utils.session
import os
import json
import pandas as pd
from datetime import datetime

# Create output directories if they don't exist
os.makedirs("raw", exist_ok=True)
os.makedirs("processed", exist_ok=True)

def install_cptac_package():
    """Install the CPTAC package if not already installed"""
    try:
        import cptac
        print("CPTAC package already installed")
        return True
    except ImportError:
        print("Installing CPTAC package...")
        import subprocess
        result = subprocess.run(["pip", "install", "cptac"], capture_output=True, text=True)
        if result.returncode == 0:
            print("CPTAC package installed successfully")
            return True
        else:
            print(f"Error installing CPTAC package: {result.stderr}")
            return False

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
        # Get the proteomics data
        proteomics = gbm.get_proteomics()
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
        return None

def extract_clinical_data(gbm):
    """Extract clinical data from the GBM dataset"""
    print("Extracting clinical data...")
    
    try:
        # Get the clinical data
        clinical = gbm.get_clinical()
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
        return None

def extract_phosphoproteomics_data(gbm):
    """Extract phosphoproteomics data from the GBM dataset"""
    print("Extracting phosphoproteomics data...")
    
    try:
        # Get the phosphoproteomics data
        phospho = gbm.get_phosphoproteomics()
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
        return None

def get_available_data_types(gbm):
    """Get all available data types in the GBM dataset"""
    print("Getting available data types...")
    
    try:
        # Get the available data types
        data_types = gbm.list_data()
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
    print("Starting CPTAC GBM data download...")
    
    # Install the CPTAC package
    if not install_cptac_package():
        print("Failed to install CPTAC package. Exiting.")
        return
    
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
