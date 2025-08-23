#!/usr/bin/env python3
"""
TCGA Glioblastoma Data Downloader

This script downloads genomic data for Glioblastoma Multiforme (GBM) from TCGA
using the GDC API. It retrieves gene expression, mutation, and clinical data
for GBM patients.

Usage:
    python download_tcga_gbm.py

Output:
    - gene_expression.tsv: Gene expression data
    - mutations.tsv: Mutation data
    - clinical.tsv: Clinical data
    - metadata.json: Metadata about the downloaded files
"""

import requests
import json
import os
import pandas as pd
from datetime import datetime

# Create output directories if they don't exist
os.makedirs("raw", exist_ok=True)
os.makedirs("processed", exist_ok=True)

# GDC API endpoints
cases_endpt = "https://api.gdc.cancer.gov/cases"
files_endpt = "https://api.gdc.cancer.gov/files"
data_endpt = "https://api.gdc.cancer.gov/data"

def get_gbm_case_ids():
    """Get all GBM case IDs from TCGA"""
    print("Retrieving GBM case IDs...")
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.project.project_id",
                    "value": ["TCGA-GBM"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "cases.disease_type",
                    "value": ["Glioblastoma Multiforme"]
                }
            }
        ]
    }
    
    fields = [
        "case_id",
        "submitter_id",
        "diagnoses.age_at_diagnosis",
        "diagnoses.vital_status",
        "diagnoses.days_to_death",
        "diagnoses.days_to_last_follow_up"
    ]
    
    params = {
        "filters": json.dumps(filters),
        "fields": ",".join(fields),
        "format": "JSON",
        "size": "1000"
    }
    
    response = requests.get(cases_endpt, params=params)
    
    if response.status_code == 200:
        data = json.loads(response.content)
        case_ids = [case["case_id"] for case in data["data"]["hits"]]
        print(f"Found {len(case_ids)} GBM cases")
        
        # Save case metadata
        with open("raw/gbm_case_metadata.json", "w") as f:
            json.dump(data, f, indent=2)
            
        return case_ids
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def get_gene_expression_data(case_ids):
    """Get gene expression data for GBM cases"""
    print("Retrieving gene expression data...")
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.case_id",
                    "value": case_ids
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_type",
                    "value": ["Gene Expression Quantification"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.experimental_strategy",
                    "value": ["RNA-Seq"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.analysis.workflow_type",
                    "value": ["STAR - Counts"]
                }
            }
        ]
    }
    
    fields = [
        "file_id",
        "file_name",
        "cases.submitter_id",
        "cases.case_id",
        "data_type",
        "data_format",
        "experimental_strategy",
        "file_size"
    ]
    
    params = {
        "filters": json.dumps(filters),
        "fields": ",".join(fields),
        "format": "JSON",
        "size": "1000"
    }
    
    response = requests.get(files_endpt, params=params)
    
    if response.status_code == 200:
        data = json.loads(response.content)
        file_ids = [file["file_id"] for file in data["data"]["hits"]]
        print(f"Found {len(file_ids)} gene expression files")
        
        # Save file metadata
        with open("raw/gene_expression_metadata.json", "w") as f:
            json.dump(data, f, indent=2)
            
        return file_ids
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def get_mutation_data(case_ids):
    """Get mutation data for GBM cases"""
    print("Retrieving mutation data...")
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.case_id",
                    "value": case_ids
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_type",
                    "value": ["Masked Somatic Mutation"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_format",
                    "value": ["MAF"]
                }
            }
        ]
    }
    
    fields = [
        "file_id",
        "file_name",
        "cases.submitter_id",
        "cases.case_id",
        "data_type",
        "data_format",
        "experimental_strategy",
        "file_size"
    ]
    
    params = {
        "filters": json.dumps(filters),
        "fields": ",".join(fields),
        "format": "JSON",
        "size": "1000"
    }
    
    response = requests.get(files_endpt, params=params)
    
    if response.status_code == 200:
        data = json.loads(response.content)
        file_ids = [file["file_id"] for file in data["data"]["hits"]]
        print(f"Found {len(file_ids)} mutation files")
        
        # Save file metadata
        with open("raw/mutation_metadata.json", "w") as f:
            json.dump(data, f, indent=2)
            
        return file_ids
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def get_clinical_data(case_ids):
    """Get clinical data for GBM cases"""
    print("Retrieving clinical data...")
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.case_id",
                    "value": case_ids
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_type",
                    "value": ["Clinical Supplement"]
                }
            }
        ]
    }
    
    fields = [
        "file_id",
        "file_name",
        "cases.submitter_id",
        "cases.case_id",
        "data_type",
        "data_format",
        "file_size"
    ]
    
    params = {
        "filters": json.dumps(filters),
        "fields": ",".join(fields),
        "format": "JSON",
        "size": "1000"
    }
    
    response = requests.get(files_endpt, params=params)
    
    if response.status_code == 200:
        data = json.loads(response.content)
        file_ids = [file["file_id"] for file in data["data"]["hits"]]
        print(f"Found {len(file_ids)} clinical files")
        
        # Save file metadata
        with open("raw/clinical_metadata.json", "w") as f:
            json.dump(data, f, indent=2)
            
        return file_ids
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def download_files(file_ids, directory="raw"):
    """Download files from GDC"""
    print(f"Downloading {len(file_ids)} files...")
    
    if not file_ids:
        print("No files to download")
        return
    
    # Prepare the parameters for the POST request
    params = {"ids": file_ids}
    
    # Send the request
    response = requests.post(
        data_endpt,
        data=json.dumps(params),
        headers={
            "Content-Type": "application/json"
        }
    )
    
    if response.status_code == 200:
        # Get the file name from the Content-Disposition header
        content_disposition = response.headers.get("Content-Disposition")
        if content_disposition:
            filename = content_disposition.split("filename=")[1].strip("\"")
        else:
            filename = f"gdc_download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tar.gz"
        
        # Save the file
        filepath = os.path.join(directory, filename)
        with open(filepath, "wb") as f:
            f.write(response.content)
        
        print(f"Downloaded {filepath}")
        return filepath
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return None

def main():
    """Main function to download TCGA GBM data"""
    print("Starting TCGA GBM data download...")
    
    # Get GBM case IDs
    case_ids = get_gbm_case_ids()
    
    if not case_ids:
        print("No GBM cases found. Exiting.")
        return
    
    # Get gene expression data
    gene_expr_file_ids = get_gene_expression_data(case_ids)
    
    # Get mutation data
    mutation_file_ids = get_mutation_data(case_ids)
    
    # Get clinical data
    clinical_file_ids = get_clinical_data(case_ids)
    
    # Download files
    if gene_expr_file_ids:
        download_files(gene_expr_file_ids[:10])  # Limit to 10 files for testing
    
    if mutation_file_ids:
        download_files(mutation_file_ids[:10])  # Limit to 10 files for testing
    
    if clinical_file_ids:
        download_files(clinical_file_ids[:10])  # Limit to 10 files for testing
    
    print("TCGA GBM data download complete.")

if __name__ == "__main__":
    main()
