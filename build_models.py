#!/usr/bin/env python3
"""
Model Building Script for GBM Research

This script builds and trains various machine learning models for early detection
of Glioblastoma Multiforme (GBM) using multi-omics data (genomic, proteomic, and metabolomic).
It implements Random Forest, SVM with RFE, MLP with SHAP, Gradient Boosting, and Decision Trees.

Usage:
    python build_models.py

Output:
    - models/trained_models/: Directory containing trained model files
    - models/results/: Directory containing model performance metrics and visualizations
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import joblib
import shap

# Create output directories if they don't exist
os.makedirs("trained_models", exist_ok=True)
os.makedirs("results", exist_ok=True)

def load_unified_data():
    """Load the unified multi-omics dataset"""
    try:
        # Check if the file exists
        if os.path.exists("../data/unified/unified_dataset.csv"):
            unified_df = pd.read_csv("../data/unified/unified_dataset.csv", index_col=0)
            print(f"Loaded unified dataset with {unified_df.shape[0]} samples and {unified_df.shape[1]} features")
            return unified_df
        else:
            print("Unified dataset not found. Please run unify_omics_data_type_safe.py first.")
            return None
    except Exception as e:
        print(f"Error loading unified data: {e}")
        return None

def prepare_data(unified_df):
    """Prepare data for model training by splitting features and labels"""
    print("Preparing data for model training...")
    
    # Separate features and labels
    X = unified_df.drop(['label', 'IDH_status'], axis=1)
    y = unified_df['label']  # Primary target: GBM vs control
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler for future use
    joblib.dump(scaler, "trained_models/scaler.joblib")
    
    # Create separate datasets for each omics layer
    genomic_cols = [col for col in X.columns if col.startswith('genomic_')]
    proteomic_cols = [col for col in X.columns if col.startswith('proteomic_')]
    metabolomic_cols = [col for col in X.columns if col.startswith('metabolomic_')]
    
    # Create DataFrames for each omics layer
    X_genomic = X[genomic_cols] if genomic_cols else pd.DataFrame()
    X_proteomic = X[proteomic_cols] if proteomic_cols else pd.DataFrame()
    X_metabolomic = X[metabolomic_cols] if metabolomic_cols else pd.DataFrame()
    
    # Split each omics layer into training and testing sets
    X_genomic_train = X_train[genomic_cols] if genomic_cols else pd.DataFrame()
    X_genomic_test = X_test[genomic_cols] if genomic_cols else pd.DataFrame()
    X_proteomic_train = X_train[proteomic_cols] if proteomic_cols else pd.DataFrame()
    X_proteomic_test = X_test[proteomic_cols] if proteomic_cols else pd.DataFrame()
    X_metabolomic_train = X_train[metabolomic_cols] if metabolomic_cols else pd.DataFrame()
    X_metabolomic_test = X_test[metabolomic_cols] if metabolomic_cols else pd.DataFrame()
    
    # Standardize each omics layer separately
    if not X_genomic.empty:
        genomic_scaler = StandardScaler()
        X_genomic_train_scaled = genomic_scaler.fit_transform(X_genomic_train)
        X_genomic_test_scaled = genomic_scaler.transform(X_genomic_test)
        joblib.dump(genomic_scaler, "trained_models/genomic_scaler.joblib")
    else:
        X_genomic_train_scaled = np.array([])
        X_genomic_test_scaled = np.array([])
    
    if not X_proteomic.empty:
        proteomic_scaler = StandardScaler()
        X_proteomic_train_scaled = proteomic_scaler.fit_transform(X_proteomic_train)
        X_proteomic_test_scaled = proteomic_scaler.transform(X_proteomic_test)
        joblib.dump(proteomic_scaler, "trained_models/proteomic_scaler.joblib")
    else:
        X_proteomic_train_scaled = np.array([])
        X_proteomic_test_scaled = np.array([])
    
    if not X_metabolomic.empty:
        metabolomic_scaler = StandardScaler()
        X_metabolomic_train_scaled = metabolomic_scaler.fit_transform(X_metabolomic_train)
        X_metabolomic_test_scaled = metabolomic_scaler.transform(X_metabolomic_test)
        joblib.dump(metabolomic_scaler, "trained_models/metabolomic_scaler.joblib")
    else:
        X_metabolomic_train_scaled = np.array([])
        X_metabolomic_test_scaled = np.array([])
    
    print(f"Data prepared: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples")
    
    # Return all prepared datasets
    return {
        'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'X_genomic_train': X_genomic_train, 'X_genomic_test': X_genomic_test,
        'X_proteomic_train': X_proteomic_train, 'X_proteomic_test': X_proteomic_test,
        'X_metabolomic_train': X_metabolomic_train, 'X_metabolomic_test': X_metabolomic_test,
        'X_genomic_train_scaled': X_genomic_train_scaled, 'X_genomic_test_scaled': X_genomic_test_scaled,
        'X_proteomic_train_scaled': X_proteomic_train_scaled, 'X_proteomic_test_scaled': X_proteomic_test_scaled,
        'X_metabolomic_train_scaled': X_metabolomic_train_scaled, 'X_metabolomic_test_scaled': X_metabolomic_test_scaled,
        'feature_names': X.columns.tolist(),
        'genomic_cols': genomic_cols,
        'proteomic_cols': proteomic_cols,
        'metabolomic_cols': metabolomic_cols
    }

def train_random_forest(data_dict):
    """Train Random Forest model on different omics layers"""
    print("Training Random Forest models...")
    
    # Initialize results dictionary
    rf_results = {}
    
    # Train on combined data
    rf_combined = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_combined.fit(data_dict['X_train_scaled'], data_dict['y_train'])
    y_pred_combined = rf_combined.predict(data_dict['X_test_scaled'])
    y_prob_combined = rf_combined.predict_proba(data_dict['X_test_scaled'])[:, 1]
    
    # Calculate metrics
    accuracy_combined = accuracy_score(data_dict['y_test'], y_pred_combined)
    precision_combined = precision_score(data_dict['y_test'], y_pred_combined)
    recall_combined = recall_score(data_dict['y_test'], y_pred_combined)
    f1_combined = f1_score(data_dict['y_test'], y_pred_combined)
    auc_combined = roc_auc_score(data_dict['y_test'], y_prob_combined)
    
    # Store results
    rf_results['combined'] = {
        'model': rf_combined,
        'accuracy': accuracy_combined,
        'precision': precision_combined,
        'recall': recall_combined,
        'f1': f1_combined,
        'auc': auc_combined,
        'y_pred': y_pred_combined,
        'y_prob': y_prob_combined
    }
    
    # Train on genomic data if available
    if len(data_dict['genomic_cols']) > 0:
        rf_genomic = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_genomic.fit(data_dict['X_genomic_train_scaled'], data_dict['y_train'])
        y_pred_genomic = rf_genomic.predict(data_dict['X_genomic_test_scaled'])
        y_prob_genomic = rf_genomic.predict_proba(data_dict['X_genomic_test_scaled'])[:, 1]
        
        # Calculate metrics
        accuracy_genomic = accuracy_score(data_dict['y_test'], y_pred_genomic)
        precision_genomic = precision_score(data_dict['y_test'], y_pred_genomic)
        recall_genomic = recall_score(data_dict['y_test'], y_pred_genomic)
        f1_genomic = f1_score(data_dict['y_test'], y_pred_genomic)
        auc_genomic = roc_auc_score(data_dict['y_test'], y_prob_genomic)
        
        # Store results
        rf_results['genomic'] = {
            'model': rf_genomic,
            'accuracy': accuracy_genomic,
            'precision': precision_genomic,
            'recall': recall_genomic,
            'f1': f1_genomic,
            'auc': auc_genomic,
            'y_pred': y_pred_genomic,
            'y_prob': y_prob_genomic
        }
    
    # Train on proteomic data if available
    if len(data_dict['proteomic_cols']) > 0:
        rf_proteomic = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_proteomic.fit(data_dict['X_proteomic_train_scaled'], data_dict['y_train'])
        y_pred_proteomic = rf_proteomic.predict(data_dict['X_proteomic_test_scaled'])
        y_prob_proteomic = rf_proteomic.predict_proba(data_dict['X_proteomic_test_scaled'])[:, 1]
        
        # Calculate metrics
        accuracy_proteomic = accuracy_score(data_dict['y_test'], y_pred_proteomic)
        precision_proteomic = precision_score(data_dict['y_test'], y_pred_proteomic)
        recall_proteomic = recall_score(data_dict['y_test'], y_pred_proteomic)
        f1_proteomic = f1_score(data_dict['y_test'], y_pred_proteomic)
        auc_proteomic = roc_auc_score(data_dict['y_test'], y_prob_proteomic)
        
        # Store results
        rf_results['proteomic'] = {
            'model': rf_proteomic,
            'accuracy': accuracy_proteomic,
            'precision': precision_proteomic,
            'recall': recall_proteomic,
            'f1': f1_proteomic,
            'auc': auc_proteomic,
            'y_pred': y_pred_proteomic,
            'y_prob': y_prob_proteomic
        }
    
    # Train on metabolomic data if available
    if len(data_dict['metabolomic_cols']) > 0:
        rf_metabolomic = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_metabolomic.fit(data_dict['X_metabolomic_train_scaled'], data_dict['y_train'])
        y_pred_metabolomic = rf_metabolomic.predict(data_dict['X_metabolomic_test_scaled'])
        y_prob_metabolomic = rf_metabolomic.predict_proba(data_dict['X_metabolomic_test_scaled'])[:, 1]
        
        # Calculate metrics
        accuracy_metabolomic = accuracy_score(data_dict['y_test'], y_pred_metabolomic)
        precision_metabolomic = precision_score(data_dict['y_test'], y_pred_metabolomic)
        recall_metabolomic = recall_score(data_dict['y_test'], y_pred_metabolomic)
        f1_metabolomic = f1_score(data_dict['y_test'], y_pred_metabolomic)
        auc_metabolomic = roc_auc_score(data_dict['y_test'], y_prob_metabolomic)
        
        # Store results
        rf_results['metabolomic'] = {
            'model': rf_metabolomic,
            'accuracy': accuracy_metabolomic,
            'precision': precision_metabolomic,
            'recall': recall_metabolomic,
            'f1': f1_metabolomic,
            'auc': auc_metabolomic,
            'y_pred': y_pred_metabolomic,
            'y_prob': y_prob_metabolomic
        }
    
    # Save models
    for data_type, result in rf_results.items():
        joblib.dump(result['model'], f"trained_models/random_forest_{data_type}.joblib")
    
    print("Random Forest models trained and saved.")
    return rf_results

def train_svm_with_rfe(data_dict):
    """Train SVM model with Recursive Feature Elimination on different omics layers"""
    print("Training SVM models with RFE...")
    
    # Initialize results dictionary
    svm_results = {}
    
    # Train on combined data
    # Use RFE to select top features
    svm_combined = SVC(kernel='linear', probability=True, random_state=42)
    rfe_combined = RFE(estimator=svm_combined, n_features_to_select=min(100, data_dict['X_train_scaled'].shape[1]), step=10)
    rfe_combined.fit(data_dict['X_train_scaled'], data_dict['y_train'])
    
    # Train SVM on selected features
    X_train_rfe = rfe_combined.transform(data_dict['X_train_scaled'])
    X_test_rfe = rfe_combined.transform(data_dict['X_test_scaled'])
    svm_combined.fit(X_train_rfe, data_dict['y_train'])
    
    y_pred_combined = svm_combined.predict(X_test_rfe)
    y_prob_combined = svm_combined.predict_proba(X_test_rfe)[:, 1]
    
    # Calculate metrics
    accuracy_combined = accuracy_score(data_dict['y_test'], y_pred_combined)
    precision_combined = precision_score(data_dict['y_test'], y_pred_combined)
    recall_combined = recall_score(data_dict['y_test'], y_pred_combined)
    f1_combined = f1_score(data_dict['y_test'], y_pred_combined)
    auc_combined = roc_auc_score(data_dict['y_test'], y_prob_combined)
    
    # Get selected feature indices
    selected_features_combined = np.where(rfe_combined.support_)[0]
    selected_feature_names_combined = [data_dict['feature_names'][i] for i in selected_features_combined]
    
    # Store results
    svm_results['combined'] = {
        'model': svm_combined,
        'rfe': rfe_combined,
        'accuracy': accuracy_combined,
        'precision': precision_combined,
        'recall': recall_combined,
        'f1': f1_combined,
        'auc': auc_combined,
        'y_pred': y_pred_combined,
        'y_prob': y_prob_combined,
        'selected_features': selected_feature_names_combined
    }
    
    # Train on genomic data if available
    if len(data_dict['genomic_cols']) > 0 and data_dict['X_genomic_train_scaled'].size > 0:
        svm_genomic = SVC(kernel='linear', probability=True, random_state=42)
        rfe_genomic = RFE(estimator=svm_genomic, n_features_to_select=min(50, data_dict['X_genomic_train_scaled'].shape[1]), step=5)
        rfe_genomic.fit(data_dict['X_genomic_train_scaled'], data_dict['y_train'])
        
        # Train SVM on selected features
        X_genomic_train_rfe = rfe_genomic.transform(data_dict['X_genomic_train_scaled'])
        X_genomic_test_rfe = rfe_genomic.transform(data_dict['X_genomic_test_scaled'])
        svm_genomic.fit(X_genomic_train_rfe, data_dict['y_train'])
        
        y_pred_genomic = svm_genomic.predict(X_genomic_test_rfe)
        y_prob_genomic = svm_genomic.predict_proba(X_genomic_test_rfe)[:, 1]
        
        # Calculate metrics
        accuracy_genomic = accuracy_score(data_dict['y_test'], y_pred_genomic)
        precision_genomic = precision_score(data_dict['y_test'], y_pred_genomic)
        recall_genomic = recall_score(data_dict['y_test'], y_pred_genomic)
        f1_genomic = f1_score(data_dict['y_test'], y_pred_genomic)
        auc_genomic = roc_auc_score(data_dict['y_test'], y_prob_genomic)
        
        # Get selected feature indices
        selected_features_genomic = np.where(rfe_genomic.support_)[0]
        selected_feature_names_genomic = [data_dict['genomic_cols'][i] for i in selected_features_genomic]
        
        # Store results
        svm_results['genomic'] = {
            'model': svm_genomic,
            'rfe': rfe_genomic,
            'accuracy': accuracy_genomic,
            'precision': precision_genomic,
            'recall': recall_genomic,
            'f1': f1_genomic,
            'auc': auc_genomic,
            'y_pred': y_pred_genomic,
            'y_prob': y_prob_genomic,
            'selected_features': selected_feature_names_genomic
        }
    
    # Train on proteomic data if available
    if len(data_dict['proteomic_cols']) > 0 and data_dict['X_proteomic_train_scaled'].size > 0:
        svm_proteomic = SVC(kernel='linear', probability=True, random_state=42)
        rfe_proteomic = RFE(estimator=svm_proteomic, n_features_to_select=min(50, data_dict['X_proteomic_train_scaled'].shape[1]), step=5)
        rfe_proteomic.fit
(Content truncated due to size limit. Use line ranges to read in chunks)