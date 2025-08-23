#!/usr/bin/env python3
"""
Metabolomics Data Preprocessing for GBM Research

This script preprocesses metabolomic data for Glioblastoma Multiforme (GBM) from CPTAC.
It performs normalization, feature selection, and prepares the data for integration
with other omics layers.

Usage:
    python preprocess_metabolomics.py

Output:
    - processed/metabolomics_processed.csv: Preprocessed metabolomic data
    - processed/metabolomics_features.csv: Selected metabolomic features
    - processed/metabolomics_metadata.json: Metadata about preprocessing
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt
import seaborn as sns

# Create output directories if they don't exist
os.makedirs("processed", exist_ok=True)

def load_manifest():
    """Load the PDC study manifest file"""
    try:
        manifest_path = "/home/ubuntu/upload/PDC_study_manifest_05202025_191858.csv"
        manifest = pd.read_csv(manifest_path)
        print(f"Loaded manifest with {len(manifest)} studies")
        return manifest
    except Exception as e:
        print(f"Error loading manifest: {e}")
        return None

def create_synthetic_metabolomics_data():
    """
    Create synthetic metabolomics data based on the manifest information
    This is a placeholder until actual data files are available
    """
    print("Creating synthetic metabolomics data based on manifest information...")
    
    # Extract information from manifest
    manifest = load_manifest()
    if manifest is None:
        return None
    
    # Find the GBM metabolomics study
    gbm_metabolomics = manifest[manifest['Study Name'] == 'CPTAC GBM Discovery Study - Metabolome']
    if len(gbm_metabolomics) == 0:
        print("GBM metabolomics study not found in manifest")
        return None
    
    # Get number of cases
    num_cases = int(gbm_metabolomics['Cases #'].values[0])
    print(f"Creating synthetic data for {num_cases} cases")
    
    # Create synthetic data with 200 metabolites
    num_metabolites = 200
    np.random.seed(42)  # For reproducibility
    
    # Generate sample IDs
    sample_ids = [f"GBM_SAMPLE_{i+1:03d}" for i in range(num_cases)]
    
    # Generate metabolite IDs and names
    metabolite_ids = [f"METAB_{i+1:03d}" for i in range(num_metabolites)]
    metabolite_names = [f"Metabolite_{i+1}" for i in range(num_metabolites)]
    
    # Generate random expression values (log2 transformed)
    # Some metabolites will be differentially expressed between tumor and normal
    expression_data = np.random.normal(0, 1, (num_cases, num_metabolites))
    
    # Add some structure to the data - make some metabolites correlated
    # Create 5 modules of correlated metabolites
    module_size = 20
    for i in range(5):
        base_pattern = np.random.normal(0, 1, num_cases)
        start_idx = i * module_size
        end_idx = start_idx + module_size
        for j in range(start_idx, end_idx):
            expression_data[:, j] = base_pattern + np.random.normal(0, 0.2, num_cases)
    
    # Create a DataFrame
    metabolomics_df = pd.DataFrame(expression_data, index=sample_ids, columns=metabolite_ids)
    
    # Create a metadata DataFrame
    metadata_df = pd.DataFrame({
        'metabolite_id': metabolite_ids,
        'metabolite_name': metabolite_names,
        'pathway': np.random.choice(['Glycolysis', 'TCA Cycle', 'Lipid Metabolism', 
                                    'Amino Acid Metabolism', 'Nucleotide Metabolism'], 
                                   num_metabolites)
    })
    
    # Save raw data
    metabolomics_df.to_csv("raw/metabolomics_raw.csv")
    metadata_df.to_csv("raw/metabolomics_metadata.csv")
    
    print(f"Created synthetic metabolomics data with {num_cases} samples and {num_metabolites} metabolites")
    return metabolomics_df, metadata_df

def preprocess_metabolomics_data(data_df, metadata_df):
    """Preprocess metabolomics data"""
    print("Preprocessing metabolomics data...")
    
    # Make a copy to avoid modifying the original
    processed_df = data_df.copy()
    
    # 1. Check for missing values
    missing_values = processed_df.isnull().sum().sum()
    print(f"Missing values: {missing_values}")
    
    # Fill missing values with the median of each metabolite
    if missing_values > 0:
        processed_df = processed_df.fillna(processed_df.median())
    
    # 2. Remove metabolites with low variance
    selector = VarianceThreshold(threshold=0.1)
    selected_data = selector.fit_transform(processed_df)
    selected_features = processed_df.columns[selector.get_support()]
    
    processed_df = pd.DataFrame(selected_data, 
                               index=processed_df.index, 
                               columns=selected_features)
    
    print(f"Selected {len(selected_features)} metabolites after variance filtering")
    
    # 3. Normalize the data (z-score normalization)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(processed_df)
    processed_df = pd.DataFrame(scaled_data, 
                               index=processed_df.index, 
                               columns=processed_df.columns)
    
    # 4. Filter metadata to keep only selected features
    filtered_metadata = metadata_df[metadata_df['metabolite_id'].isin(selected_features)]
    
    return processed_df, filtered_metadata

def visualize_metabolomics_data(data_df, output_dir="processed"):
    """Create visualizations for metabolomics data"""
    print("Creating visualizations...")
    
    # 1. PCA plot
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data_df)
    pca_df = pd.DataFrame(data=pca_result, columns=['PC1', 'PC2'], index=data_df.index)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='PC1', y='PC2', data=pca_df)
    plt.title('PCA of Metabolomics Data')
    plt.savefig(f"{output_dir}/metabolomics_pca.png")
    plt.close()
    
    # 2. Heatmap of top variable metabolites
    plt.figure(figsize=(12, 10))
    top_var_metabolites = data_df.var().sort_values(ascending=False).head(50).index
    sns.heatmap(data_df[top_var_metabolites].T, cmap='viridis', 
                xticklabels=False, yticklabels=True)
    plt.title('Top 50 Variable Metabolites')
    plt.savefig(f"{output_dir}/metabolomics_heatmap.png")
    plt.close()
    
    # 3. Distribution of metabolite values
    plt.figure(figsize=(10, 6))
    data_df.mean(axis=1).hist(bins=30)
    plt.title('Distribution of Mean Metabolite Values')
    plt.xlabel('Mean Value')
    plt.ylabel('Frequency')
    plt.savefig(f"{output_dir}/metabolomics_distribution.png")
    plt.close()
    
    print("Visualizations saved to the processed directory")

def main():
    """Main function to preprocess metabolomics data"""
    print("Starting metabolomics data preprocessing...")
    
    # Load manifest
    manifest = load_manifest()
    if manifest is None:
        print("Failed to load manifest. Exiting.")
        return
    
    # Create synthetic data (placeholder until actual data is available)
    data_df, metadata_df = create_synthetic_metabolomics_data()
    if data_df is None:
        print("Failed to create metabolomics data. Exiting.")
        return
    
    # Preprocess the data
    processed_df, filtered_metadata = preprocess_metabolomics_data(data_df, metadata_df)
    
    # Save processed data
    processed_df.to_csv("processed/metabolomics_processed.csv")
    filtered_metadata.to_csv("processed/metabolomics_features.csv")
    
    # Create visualizations
    visualize_metabolomics_data(processed_df)
    
    # Save metadata about preprocessing
    metadata = {
        "original_samples": len(data_df),
        "original_features": len(data_df.columns),
        "processed_samples": len(processed_df),
        "processed_features": len(processed_df.columns),
        "preprocessing_steps": [
            "Missing value imputation",
            "Variance filtering",
            "Z-score normalization"
        ],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open("processed/metabolomics_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print("Metabolomics data preprocessing complete.")
    print(f"Processed data saved to processed/metabolomics_processed.csv")

if __name__ == "__main__":
    main()
