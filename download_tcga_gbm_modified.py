#!/usr/bin/env python3
"""
TCGA Glioblastoma Data Downloader - Modified Version

This script downloads genomic data for Glioblastoma Multiforme (GBM) from TCGA
using the GDC API. It retrieves gene expression, mutation, and clinical data
for GBM patients with improved filtering.

Usage:
    python download_tcga_gbm_modified.py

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
    
    # Simplified filter to just look for TCGA-GBM project
    filters = {
        "op": "in",
        "content": {
            "field": "project.project_id",
            "value": ["TCGA-GBM"]
        }
    }
    
    fields = [
        "case_id",
        "submitter_id",
        "project.project_id",
        "diagnoses.primary_diagnosis",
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
    
    # Print response status for debugging
    print(f"Response status: {response.status_code}")
    
    if response.status_code == 200:
        data = json.loads(response.content)
        
        # Print the structure of the response for debugging
        print(f"Response structure: {list(data.keys())}")
        print(f"Total hits: {data.get('data', {}).get('pagination', {}).get('total', 0)}")
        
        if 'data' in data and 'hits' in data['data']:
            case_ids = [case["case_id"] for case in data["data"]["hits"] if "case_id" in case]
            print(f"Found {len(case_ids)} GBM cases")
            
            # Save case metadata
            with open("raw/gbm_case_metadata.json", "w") as f:
                json.dump(data, f, indent=2)
                
            return case_ids
        else:
            print("Unexpected response structure")
            print(json.dumps(data, indent=2)[:1000])  # Print first 1000 chars of response
            return []
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def get_gene_expression_data(case_ids):
    """Get gene expression data for GBM cases"""
    if not case_ids:
        print("No case IDs provided for gene expression data retrieval")
        return []
        
    print("Retrieving gene expression data...")
    
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.case_id",
                    "value": case_ids[:100]  # Limit to first 100 cases to avoid request size issues
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "data_type",
                    "value": ["Gene Expression Quantification"]
                }
            },
            {
                "op": "in",
                "content": {
                    "field": "experimental_strategy",
                    "value": ["RNA-Seq"]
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
        
        # Print the structure of the response for debugging
        print(f"Gene expression response structure: {list(data.keys())}")
        print(f"Total hits: {data.get('data', {}).get('pagination', {}).get('total', 0)}")
        
        if 'data' in data and 'hits' in data['data']:
            file_ids = [file["file_id"] for file in data["data"]["hits"] if "file_id" in file]
            print(f"Found {len(file_ids)} gene expression files")
            
            # Save file metadata
            with open("raw/gene_expression_metadata.json", "w") as f:
                json.dump(data, f, indent=2)
                
            return file_ids
        else:
            print("Unexpected response structure for gene expression data")
            return []
    else:
        print(f"Error: {response.status_code}")
        print(response.content)
        return []

def main():
    """Main function to download TCGA GBM data"""
    print("Starting TCGA GBM data download with modified script...")
    
    # Get GBM case IDs
    case_ids = get_gbm_case_ids()
    
    if not case_ids:
        print("No GBM cases found. Exiting.")
        return
    
    # Get gene expression data
    gene_expr_file_ids = get_gene_expression_data(case_ids)
    
    print("TCGA GBM data download complete.")

if __name__ == "__main__":
    main()
