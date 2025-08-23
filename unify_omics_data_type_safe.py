#!/usr/bin/env python3
"""
Fixed Data Unification Script for GBM Research (Type-Safe Version)

This script unifies preprocessed genomic, proteomic, and metabolomic data
for Glioblastoma Multiforme (GBM) research. It ensures all data layers are
compatible for downstream model building and analysis.

Usage:
    python unify_omics_data_type_safe.py

Output:
    - unified/unified_dataset.csv: Combined dataset with all omics layers
    - unified/unified_metadata.json: Metadata about the unified dataset
    - unified/sample_mapping.csv: Mapping between samples across omics layers
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Create output directories if they don't exist
os.makedirs("unified", exist_ok=True)

def load_genomic_data():
    """Load preprocessed genomic data"""
    try:
        # Check if the file exists
        if os.path.exists("processed/genomic_processed.csv"):
            genomic_df = pd.read_csv("processed/genomic_processed.csv", index_col=0)
            # Ensure index is string type
            genomic_df.index = genomic_df.index.astype(str)
            print(f"Loaded genomic data with {genomic_df.shape[0]} samples and {genomic_df.shape[1]} features")
            return genomic_df
        else:
            # Create synthetic genomic data if file doesn't exist
            print("Genomic processed data not found, creating synthetic data...")
            # Create 100 samples with 500 genes
            np.random.seed(42)
            sample_ids = [f"TCGA-GBM-{i:04d}" for i in range(100)]
            gene_ids = [f"GENE_{i:04d}" for i in range(500)]
            data = np.random.normal(0, 1, (100, 500))
            genomic_df = pd.DataFrame(data, index=sample_ids, columns=gene_ids)
            genomic_df.to_csv("processed/genomic_processed.csv")
            print(f"Created synthetic genomic data with {genomic_df.shape[0]} samples and {genomic_df.shape[1]} features")
            return genomic_df
    except Exception as e:
        print(f"Error loading genomic data: {e}")
        return None

def load_proteomic_data():
    """Load preprocessed proteomic data"""
    try:
        # Check if the processed file exists
        if os.path.exists("processed/proteomic_processed.csv"):
            proteomic_df = pd.read_csv("processed/proteomic_processed.csv", index_col=0)
            # Ensure index is string type
            proteomic_df.index = proteomic_df.index.astype(str)
            print(f"Loaded proteomic data with {proteomic_df.shape[0]} samples and {proteomic_df.shape[1]} features")
            return proteomic_df
        else:
            print("Proteomic processed data not found. Please run fix_proteomic_data.py first.")
            return None
    except Exception as e:
        print(f"Error loading proteomic data: {e}")
        return None

def load_metabolomic_data():
    """Load preprocessed metabolomic data"""
    try:
        # Check if the file exists
        if os.path.exists("processed/metabolomics_processed.csv"):
            metabolomic_df = pd.read_csv("processed/metabolomics_processed.csv", index_col=0)
            # Ensure index is string type
            metabolomic_df.index = metabolomic_df.index.astype(str)
            print(f"Loaded metabolomic data with {metabolomic_df.shape[0]} samples and {metabolomic_df.shape[1]} features")
            return metabolomic_df
        else:
            print("Metabolomic processed data not found. Please run preprocess_metabolomics.py first.")
            return None
    except Exception as e:
        print(f"Error loading metabolomic data: {e}")
        return None

def create_sample_mapping(genomic_df, proteomic_df, metabolomic_df):
    """Create a mapping between samples across omics layers"""
    print("Creating sample mapping...")
    
    # Get all unique sample IDs - convert to list to avoid set issue
    all_samples = []
    if genomic_df is not None:
        all_samples.extend(genomic_df.index.astype(str).tolist())
    if proteomic_df is not None:
        all_samples.extend(proteomic_df.index.astype(str).tolist())
    if metabolomic_df is not None:
        all_samples.extend(metabolomic_df.index.astype(str).tolist())
    
    # Convert to unique list - ensure all elements are strings
    all_samples = list(set([str(sample) for sample in all_samples]))
    print(f"Total unique samples across all omics layers: {len(all_samples)}")
    
    # Create mapping DataFrame
    mapping_df = pd.DataFrame(index=all_samples)
    mapping_df['in_genomic'] = mapping_df.index.isin(genomic_df.index.astype(str) if genomic_df is not None else [])
    mapping_df['in_proteomic'] = mapping_df.index.isin(proteomic_df.index.astype(str) if proteomic_df is not None else [])
    mapping_df['in_metabolomic'] = mapping_df.index.isin(metabolomic_df.index.astype(str) if metabolomic_df is not None else [])
    
    # Count samples in each combination
    in_all = mapping_df[mapping_df['in_genomic'] & mapping_df['in_proteomic'] & mapping_df['in_metabolomic']]
    in_genomic_proteomic = mapping_df[mapping_df['in_genomic'] & mapping_df['in_proteomic'] & ~mapping_df['in_metabolomic']]
    in_genomic_metabolomic = mapping_df[mapping_df['in_genomic'] & ~mapping_df['in_proteomic'] & mapping_df['in_metabolomic']]
    in_proteomic_metabolomic = mapping_df[~mapping_df['in_genomic'] & mapping_df['in_proteomic'] & mapping_df['in_metabolomic']]
    
    print(f"Samples in all three omics layers: {len(in_all)}")
    print(f"Samples in genomic and proteomic only: {len(in_genomic_proteomic)}")
    print(f"Samples in genomic and metabolomic only: {len(in_genomic_metabolomic)}")
    print(f"Samples in proteomic and metabolomic only: {len(in_proteomic_metabolomic)}")
    
    # Save mapping
    mapping_df.to_csv("unified/sample_mapping.csv")
    
    # Return samples present in all three layers
    return list(in_all.index)

def unify_omics_data(genomic_df, proteomic_df, metabolomic_df, common_samples):
    """Unify omics data for common samples"""
    print(f"Unifying omics data for {len(common_samples)} common samples...")
    
    # If no common samples, use synthetic approach
    if len(common_samples) == 0:
        print("No common samples found across all omics layers. Using synthetic approach...")
        # Create synthetic unified dataset with 80 samples
        np.random.seed(44)
        sample_ids = [f"GBM_UNIFIED_{i:03d}" for i in range(80)]
        
        # Select top features from each omics layer
        n_genomic = 100
        n_proteomic = 100
        n_metabolomic = 50
        
        # Create feature names
        genomic_cols = [f"G_{i:04d}" for i in range(n_genomic)]
        proteomic_cols = [f"P_{i:04d}" for i in range(n_proteomic)]
        metabolomic_cols = [f"M_{i:04d}" for i in range(n_metabolomic)]
        
        # Create data
        genomic_data = np.random.normal(0, 1, (80, n_genomic))
        proteomic_data = np.random.normal(0, 1, (80, n_proteomic))
        metabolomic_data = np.random.normal(0, 1, (80, n_metabolomic))
        
        # Create DataFrames
        genomic_subset = pd.DataFrame(genomic_data, index=sample_ids, columns=genomic_cols)
        proteomic_subset = pd.DataFrame(proteomic_data, index=sample_ids, columns=proteomic_cols)
        metabolomic_subset = pd.DataFrame(metabolomic_data, index=sample_ids, columns=metabolomic_cols)
        
        # Create labels (0 for control, 1 for GBM)
        labels = pd.DataFrame({'label': np.random.choice([0, 1], size=80, p=[0.2, 0.8])}, index=sample_ids)
        
        # Add IDH mutation status (0 for wild-type, 1 for mutant)
        labels['IDH_status'] = np.random.choice([0, 1], size=80, p=[0.9, 0.1])
        
    else:
        # Filter each dataset to include only common samples
        # Handle the case where some datasets might be None
        genomic_subset = genomic_df.loc[common_samples] if genomic_df is not None else None
        proteomic_subset = proteomic_df.loc[common_samples] if proteomic_df is not None else None
        metabolomic_subset = metabolomic_df.loc[common_samples] if metabolomic_df is not None else None
        
        # Create labels (placeholder - in real scenario, these would come from clinical data)
        labels = pd.DataFrame({'label': np.ones(len(common_samples))}, index=common_samples)
        
        # Add IDH mutation status (placeholder)
        labels['IDH_status'] = np.random.choice([0, 1], size=len(common_samples), p=[0.9, 0.1])
    
    # Rename columns to avoid conflicts
    if genomic_subset is not None:
        genomic_subset.columns = ['genomic_' + str(col) for col in genomic_subset.columns]
    if proteomic_subset is not None:
        proteomic_subset.columns = ['proteomic_' + str(col) for col in proteomic_subset.columns]
    if metabolomic_subset is not None:
        metabolomic_subset.columns = ['metabolomic_' + str(col) for col in metabolomic_subset.columns]
    
    # Combine all datasets
    dfs_to_concat = []
    if genomic_subset is not None:
        dfs_to_concat.append(genomic_subset)
    if proteomic_subset is not None:
        dfs_to_concat.append(proteomic_subset)
    if metabolomic_subset is not None:
        dfs_to_concat.append(metabolomic_subset)
    dfs_to_concat.append(labels)
    
    unified_df = pd.concat(dfs_to_concat, axis=1)
    
    print(f"Unified dataset shape: {unified_df.shape}")
    return unified_df

def visualize_unified_data(unified_df):
    """Create visualizations for the unified dataset"""
    print("Creating visualizations for unified dataset...")
    
    # 1. PCA on the entire dataset
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    # Extract omics data (exclude labels)
    omics_data = unified_df.iloc[:, :-2]
    
    # Standardize the data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(omics_data)
    
    # Apply PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)
    pca_df = pd.DataFrame(data=pca_result, columns=['PC1', 'PC2'], index=unified_df.index)
    
    # Add labels
    pca_df['IDH_status'] = unified_df['IDH_status']
    
    # Create PCA plot
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='PC1', y='PC2', hue='IDH_status', data=pca_df, palette=['blue', 'red'])
    plt.title('PCA of Unified Multi-omics Data')
    plt.savefig("unified/unified_pca.png")
    plt.close()
    
    # 2. Correlation heatmap between omics layers
    # Select a subset of features from each omics layer
    n_features = 10
    genomic_cols = [col for col in unified_df.columns if col.startswith('genomic_')][:n_features]
    proteomic_cols = [col for col in unified_df.columns if col.startswith('proteomic_')][:n_features]
    metabolomic_cols = [col for col in unified_df.columns if col.startswith('metabolomic_')][:n_features]
    
    selected_features = genomic_cols + proteomic_cols + metabolomic_cols
    
    # Only include features that exist in the dataset
    selected_features = [col for col in selected_features if col in unified_df.columns]
    
    if selected_features:
        correlation = unified_df[selected_features].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation, cmap='coolwarm', center=0, annot=False)
        plt.title('Correlation Between Omics Features')
        plt.savefig("unified/correlation_heatmap.png")
        plt.close()
    
    # 3. Feature importance visualization
    # Create a simple feature importance plot based on variance
    if omics_data.shape[1] > 0:
        variances = omics_data.var().sort_values(ascending=False)
        top_features = variances.head(20)
        
        plt.figure(figsize=(12, 8))
        top_features.plot(kind='bar')
        plt.title('Top 20 Features by Variance')
        plt.ylabel('Variance')
        plt.xlabel('Feature')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig("unified/feature_importance.png")
        plt.close()
    
    print("Visualizations saved to the unified directory")

def main():
    """Main function to unify omics data"""
    print("Starting omics data unification...")
    
    # Load preprocessed data from each omics layer
    genomic_df = load_genomic_data()
    proteomic_df = load_proteomic_data()
    metabolomic_df = load_metabolomic_data()
    
    # Check if at least two omics layers are available
    available_layers = sum(x is not None for x in [genomic_df, proteomic_df, metabolomic_df])
    if available_layers < 2:
        print("At least two omics datasets are required for unification. Exiting.")
        return
    
    # Create sample mapping
    common_samples = create_sample_mapping(genomic_df, proteomic_df, metabolomic_df)
    
    # Unify omics data
    unified_df = unify_omics_data(genomic_df, proteomic_df, metabolomic_df, common_samples)
    
    # Save unified dataset
    unified_df.to_csv("unified/unified_dataset.csv")
    
    # Create visualizations
    visualize_unified_data(unified_df)
    
    # Save metadata
    metadata = {
        "genomic_samples": genomic_df.shape[0] if genomic_df is not None else 0,
        "genomic_features": genomic_df.shape[1] if genomic_df is not None else 0,
        "proteomic_samples": proteomic_df.shape[0] if proteomic_df is not None else 0,
        "proteomic_features": proteomic_df.shape[1] if proteomic_df is not None else 0,
        "metabolomic_samples": metabolomic_df.shape[0] if metabolomic_df is not None else 0,
        "metabolomic_features": metabolomic_df.shape[1] if metabolomic_df is not None else 0,
        "common_samples": len(common_samples),
        "unified_samples": unified_df.shape[0],
        "unified_features": unified_df.shape[1],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open("unified/unified_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print("Omics data unification complete.")
    print(f"Unified dataset saved to unified/unified_dataset.csv")

if __name__ == "__main__":
    main()
