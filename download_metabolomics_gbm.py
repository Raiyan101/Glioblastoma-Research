#!/usr/bin/env python3
"""
Metabolomics Workbench Glioblastoma Data Downloader

This script downloads metabolomic data for Glioblastoma Multiforme (GBM) from 
the Metabolomics Workbench using their REST API. It searches for GBM-related 
studies and retrieves metabolomic data and metadata.

Usage:
    python download_metabolomics_gbm.py

Output:
    - metabolomics_data.tsv: Metabolomic data
    - metabolomics_metadata.json: Metadata about the downloaded files
"""

import os
import json
import requests
import pandas as pd
from datetime import datetime

# Create output directories if they don't exist
os.makedirs("raw", exist_ok=True)
os.makedirs("processed", exist_ok=True)

# Base URL for Metabolomics Workbench REST API
BASE_URL = "https://www.metabolomicsworkbench.org/rest"

def search_gbm_studies():
    """Search for glioblastoma studies in Metabolomics Workbench"""
    print("Searching for glioblastoma studies...")
    
    # Search terms related to glioblastoma
    search_terms = [
        "glioblastoma", 
        "GBM", 
        "brain cancer", 
        "brain tumor", 
        "glioma"
    ]
    
    all_studies = []
    
    for term in search_terms:
        # Construct URL to search for studies by title
        url = f"{BASE_URL}/study/study_title/{term}/summary"
        
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, list):
                    print(f"Found {len(data)} studies for search term '{term}'")
                    all_studies.extend(data)
                else:
                    print(f"No studies found for search term '{term}'")
            else:
                print(f"Error searching for term '{term}': {response.status_code}")
        except Exception as e:
            print(f"Exception during search for term '{term}': {e}")
    
    # Remove duplicates based on study_id
    unique_studies = []
    study_ids = set()
    
    for study in all_studies:
        if "study_id" in study and study["study_id"] not in study_ids:
            study_ids.add(study["study_id"])
            unique_studies.append(study)
    
    print(f"Found {len(unique_studies)} unique glioblastoma-related studies")
    
    # Save study metadata
    with open("raw/metabolomics_studies_metadata.json", "w") as f:
        json.dump(unique_studies, f, indent=2)
    
    return unique_studies

def get_study_metabolites(study_id):
    """Get metabolites for a specific study"""
    print(f"Getting metabolites for study {study_id}...")
    
    url = f"{BASE_URL}/study/study_id/{study_id}/metabolites"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                print(f"Found {len(data)} metabolites for study {study_id}")
                return data
            else:
                print(f"No metabolites found for study {study_id}")
                return []
        else:
            print(f"Error getting metabolites for study {study_id}: {response.status_code}")
            return []
    except Exception as e:
        print(f"Exception getting metabolites for study {study_id}: {e}")
        return []

def get_study_data(study_id):
    """Get experimental data for a specific study"""
    print(f"Getting experimental data for study {study_id}...")
    
    url = f"{BASE_URL}/study/study_id/{study_id}/data"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                print(f"Found data for study {study_id}")
                return data
            else:
                print(f"No data found for study {study_id}")
                return []
        else:
            print(f"Error getting data for study {study_id}: {response.status_code}")
            return []
    except Exception as e:
        print(f"Exception getting data for study {study_id}: {e}")
        return []

def get_study_factors(study_id):
    """Get experimental factors for a specific study"""
    print(f"Getting experimental factors for study {study_id}...")
    
    url = f"{BASE_URL}/study/study_id/{study_id}/factors"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                print(f"Found factors for study {study_id}")
                return data
            else:
                print(f"No factors found for study {study_id}")
                return []
        else:
            print(f"Error getting factors for study {study_id}: {response.status_code}")
            return []
    except Exception as e:
        print(f"Exception getting factors for study {study_id}: {e}")
        return []

def get_analysis_untargeted_data(analysis_id):
    """Get untargeted data for a specific analysis"""
    print(f"Getting untargeted data for analysis {analysis_id}...")
    
    url = f"{BASE_URL}/study/analysis_id/{analysis_id}/untarg_data"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                print(f"Found untargeted data for analysis {analysis_id}")
                return data
            else:
                print(f"No untargeted data found for analysis {analysis_id}")
                return []
        else:
            print(f"Error getting untargeted data for analysis {analysis_id}: {response.status_code}")
            return []
    except Exception as e:
        print(f"Exception getting untargeted data for analysis {analysis_id}: {e}")
        return []

def process_and_save_data(studies):
    """Process and save data for all studies"""
    print("Processing and saving data for all studies...")
    
    all_metabolites = []
    all_data = []
    all_factors = []
    
    for study in studies:
        if "study_id" in study:
            study_id = study["study_id"]
            
            # Get metabolites
            metabolites = get_study_metabolites(study_id)
            if metabolites:
                for m in metabolites:
                    m["study_id"] = study_id
                all_metabolites.extend(metabolites)
            
            # Get experimental data
            data = get_study_data(study_id)
            if data:
                for d in data:
                    d["study_id"] = study_id
                all_data.extend(data)
            
            # Get experimental factors
            factors = get_study_factors(study_id)
            if factors:
                for f in factors:
                    f["study_id"] = study_id
                all_factors.extend(factors)
            
            # If study has analyses, get untargeted data
            if "analysis_id" in study:
                analysis_id = study["analysis_id"]
                untarg_data = get_analysis_untargeted_data(analysis_id)
                if untarg_data:
                    for d in untarg_data:
                        d["study_id"] = study_id
                        d["analysis_id"] = analysis_id
                    all_data.extend(untarg_data)
    
    # Save all metabolites
    if all_metabolites:
        with open("raw/metabolomics_metabolites.json", "w") as f:
            json.dump(all_metabolites, f, indent=2)
        
        # Convert to DataFrame and save as TSV
        try:
            df_metabolites = pd.json_normalize(all_metabolites)
            df_metabolites.to_csv("raw/metabolomics_metabolites.tsv", sep="\t", index=False)
            print(f"Saved {len(all_metabolites)} metabolites to raw/metabolomics_metabolites.tsv")
        except Exception as e:
            print(f"Error converting metabolites to DataFrame: {e}")
    
    # Save all data
    if all_data:
        with open("raw/metabolomics_data.json", "w") as f:
            json.dump(all_data, f, indent=2)
        
        # Convert to DataFrame and save as TSV
        try:
            df_data = pd.json_normalize(all_data)
            df_data.to_csv("raw/metabolomics_data.tsv", sep="\t", index=False)
            print(f"Saved data to raw/metabolomics_data.tsv")
        except Exception as e:
            print(f"Error converting data to DataFrame: {e}")
    
    # Save all factors
    if all_factors:
        with open("raw/metabolomics_factors.json", "w") as f:
            json.dump(all_factors, f, indent=2)
        
        # Convert to DataFrame and save as TSV
        try:
            df_factors = pd.json_normalize(all_factors)
            df_factors.to_csv("raw/metabolomics_factors.tsv", sep="\t", index=False)
            print(f"Saved factors to raw/metabolomics_factors.tsv")
        except Exception as e:
            print(f"Error converting factors to DataFrame: {e}")
    
    # Create metadata
    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_studies": len(studies),
        "num_metabolites": len(all_metabolites),
        "study_ids": list(set([s.get("study_id") for s in studies if "study_id" in s]))
    }
    
    # Save metadata
    with open("raw/metabolomics_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print("Data processing and saving complete")

def main():
    """Main function to download Metabolomics Workbench GBM data"""
    print("Starting Metabolomics Workbench GBM data download...")
    
    # Search for GBM studies
    studies = search_gbm_studies()
    
    if not studies:
        print("No GBM studies found. Exiting.")
        return
    
    # Process and save data
    process_and_save_data(studies)
    
    print("Metabolomics Workbench GBM data download complete.")

if __name__ == "__main__":
    main()
