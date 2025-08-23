#!/usr/bin/env python3
"""
Fix Model Evaluation Script for GBM Research (Version 2)

This script fixes the SHAP visualization issue in the model evaluation process
and generates corrected visualizations and metrics for the trained models.

Usage:
    python fix_model_evaluation_v2.py

Output:
    - results/: Directory containing fixed model performance metrics and visualizations
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import joblib
import shap

# Ensure output directories exist
os.makedirs("results", exist_ok=True)

def load_models_and_data():
    """Load trained models and test data"""
    print("Loading trained models and test data...")
    
    # Load unified dataset
    try:
        unified_df = pd.read_csv("../data/unified/unified_dataset.csv", index_col=0)
        print(f"Loaded unified dataset with {unified_df.shape[0]} samples and {unified_df.shape[1]} features")
    except Exception as e:
        print(f"Error loading unified data: {e}")
        return None, None, None
    
    # Load trained models
    models = {}
    model_types = ['random_forest', 'svm', 'mlp', 'gradient_boosting', 'decision_tree']
    data_types = ['combined', 'genomic', 'proteomic', 'metabolomic']
    
    for model_type in model_types:
        models[model_type] = {}
        for data_type in data_types:
            model_path = f"trained_models/{model_type}_{data_type}.joblib"
            if os.path.exists(model_path):
                try:
                    models[model_type][data_type] = joblib.load(model_path)
                    print(f"Loaded {model_type} model for {data_type} data")
                except Exception as e:
                    print(f"Error loading {model_type} model for {data_type} data: {e}")
    
    # Load scalers
    scalers = {}
    scaler_types = ['scaler', 'genomic_scaler', 'proteomic_scaler', 'metabolomic_scaler']
    
    for scaler_type in scaler_types:
        scaler_path = f"trained_models/{scaler_type}.joblib"
        if os.path.exists(scaler_path):
            try:
                scalers[scaler_type] = joblib.load(scaler_path)
                print(f"Loaded {scaler_type}")
            except Exception as e:
                print(f"Error loading {scaler_type}: {e}")
    
    return unified_df, models, scalers

def prepare_data(unified_df):
    """Prepare data for model evaluation"""
    print("Preparing data for model evaluation...")
    
    # Separate features and labels
    X = unified_df.drop(['label', 'IDH_status'], axis=1)
    y = unified_df['label']  # Primary target: GBM vs control
    
    # Split data into training and testing sets (using same random_state as in build_models.py)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create separate datasets for each omics layer
    genomic_cols = [col for col in X.columns if col.startswith('genomic_')]
    proteomic_cols = [col for col in X.columns if col.startswith('proteomic_')]
    metabolomic_cols = [col for col in X.columns if col.startswith('metabolomic_')]
    
    # Create DataFrames for each omics layer
    X_genomic = X[genomic_cols] if genomic_cols else pd.DataFrame()
    X_proteomic = X[proteomic_cols] if proteomic_cols else pd.DataFrame()
    X_metabolomic = X[metabolomic_cols] if metabolomic_cols else pd.DataFrame()
    
    # Split each omics layer into training and testing sets
    X_genomic_test = X_test[genomic_cols] if genomic_cols else pd.DataFrame()
    X_proteomic_test = X_test[proteomic_cols] if proteomic_cols else pd.DataFrame()
    X_metabolomic_test = X_test[metabolomic_cols] if metabolomic_cols else pd.DataFrame()
    
    print(f"Data prepared: {X_test.shape[0]} testing samples")
    
    # Return all prepared datasets
    return {
        'X_test': X_test, 
        'y_test': y_test,
        'X_genomic_test': X_genomic_test,
        'X_proteomic_test': X_proteomic_test,
        'X_metabolomic_test': X_metabolomic_test,
        'feature_names': X.columns.tolist(),
        'genomic_cols': genomic_cols,
        'proteomic_cols': proteomic_cols,
        'metabolomic_cols': metabolomic_cols
    }

def evaluate_models(models, data_dict, scalers):
    """Evaluate trained models and generate metrics"""
    print("Evaluating models and generating metrics...")
    
    # Initialize results dictionary
    results = {}
    
    # Apply scalers to test data
    X_test_scaled = scalers['scaler'].transform(data_dict['X_test']) if 'scaler' in scalers else data_dict['X_test'].values
    
    if 'genomic_scaler' in scalers and not data_dict['X_genomic_test'].empty:
        X_genomic_test_scaled = scalers['genomic_scaler'].transform(data_dict['X_genomic_test'])
    else:
        X_genomic_test_scaled = data_dict['X_genomic_test'].values if not data_dict['X_genomic_test'].empty else np.array([])
    
    if 'proteomic_scaler' in scalers and not data_dict['X_proteomic_test'].empty:
        X_proteomic_test_scaled = scalers['proteomic_scaler'].transform(data_dict['X_proteomic_test'])
    else:
        X_proteomic_test_scaled = data_dict['X_proteomic_test'].values if not data_dict['X_proteomic_test'].empty else np.array([])
    
    if 'metabolomic_scaler' in scalers and not data_dict['X_metabolomic_test'].empty:
        X_metabolomic_test_scaled = scalers['metabolomic_scaler'].transform(data_dict['X_metabolomic_test'])
    else:
        X_metabolomic_test_scaled = data_dict['X_metabolomic_test'].values if not data_dict['X_metabolomic_test'].empty else np.array([])
    
    # Evaluate each model
    for model_type, model_dict in models.items():
        results[model_type] = {}
        
        for data_type, model in model_dict.items():
            # Select appropriate test data
            if data_type == 'combined':
                X_test_data = X_test_scaled
            elif data_type == 'genomic':
                X_test_data = X_genomic_test_scaled
            elif data_type == 'proteomic':
                X_test_data = X_proteomic_test_scaled
            elif data_type == 'metabolomic':
                X_test_data = X_metabolomic_test_scaled
            
            # Skip if no test data available
            if X_test_data.size == 0:
                print(f"Skipping {model_type} model for {data_type} data: No test data available")
                continue
            
            # Handle SVM with RFE
            if model_type == 'svm':
                # Load RFE
                rfe_path = f"trained_models/rfe_{data_type}.joblib"
                if os.path.exists(rfe_path):
                    rfe = joblib.load(rfe_path)
                    X_test_data = rfe.transform(X_test_data)
            
            # Generate predictions
            y_pred = model.predict(X_test_data)
            y_prob = model.predict_proba(X_test_data)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(data_dict['y_test'], y_pred)
            precision = precision_score(data_dict['y_test'], y_pred)
            recall = recall_score(data_dict['y_test'], y_pred)
            f1 = f1_score(data_dict['y_test'], y_pred)
            auc_score = roc_auc_score(data_dict['y_test'], y_prob)
            
            # Store results
            results[model_type][data_type] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc_score,
                'y_pred': y_pred.tolist(),
                'y_prob': y_prob.tolist()
            }
            
            print(f"Evaluated {model_type} model for {data_type} data: AUC = {auc_score:.3f}")
    
    return results, {
        'X_test_scaled': X_test_scaled,
        'X_genomic_test_scaled': X_genomic_test_scaled,
        'X_proteomic_test_scaled': X_proteomic_test_scaled,
        'X_metabolomic_test_scaled': X_metabolomic_test_scaled
    }

def generate_visualizations(results, data_dict, scaled_data, models):
    """Generate visualizations for model evaluation"""
    print("Generating visualizations...")
    
    # Create a summary DataFrame for comparison
    summary_data = []
    
    for model_name, model_results in results.items():
        for data_type, result in model_results.items():
            summary_data.append({
                'Model': model_name,
                'Data Type': data_type,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1 Score': result['f1'],
                'AUC-ROC': result['auc']
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv("results/model_comparison.csv", index=False)
    
    # Create bar plots for each metric
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
    
    for metric in metrics:
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Model', y=metric, hue='Data Type', data=summary_df)
        plt.title(f'Comparison of {metric} Across Models and Data Types')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"results/{metric.lower().replace('-', '_')}_comparison.png")
        plt.close()
    
    # Create ROC curves for each model on combined data
    plt.figure(figsize=(10, 8))
    
    for model_name, model_results in results.items():
        if 'combined' in model_results:
            result = model_results['combined']
            fpr, tpr, _ = roc_curve(data_dict['y_test'], result['y_prob'])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Different Models (Combined Data)')
    plt.legend(loc="lower right")
    plt.savefig("results/roc_curves_combined.png")
    plt.close()
    
    # Create confusion matrices for each model on combined data
    for model_name, model_results in results.items():
        if 'combined' in model_results:
            result = model_results['combined']
            cm = confusion_matrix(data_dict['y_test'], result['y_pred'])
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {model_name} (Combined Data)')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.savefig(f"results/confusion_matrix_{model_name}.png")
            plt.close()
    
    # Create feature importance plots for Random Forest models
    if 'random_forest' in models:
        for data_type, model in models['random_forest'].items():
            if hasattr(model, 'feature_importances_'):
                if data_type == 'combined':
                    feature_names = data_dict['feature_names']
                elif data_type == 'genomic':
                    feature_names = data_dict['genomic_cols']
                elif data_type == 'proteomic':
                    feature_names = data_dict['proteomic_cols']
                elif data_type == 'metabolomic':
                    feature_names = data_dict['metabolomic_cols']
                
                if len(feature_names) > 0:
                    importances = model.feature_importances_
                    indices = np.argsort(importances)[::-1]
                    
                    # Take top 20 features
                    top_n = min(20, len(feature_names))
                    
                    plt.figure(figsize=(12, 8))
                    plt.title(f'Feature Importance - Random Forest ({data_type.capitalize()} Data)')
                    plt.bar(range(top_n), importances[indices[:top_n]], align='center')
                    plt.xticks(range(top_n), [feature_names[i] for i in indices[:top_n]], rotation=90)
                    plt.tight_layout()
                    plt.savefig(f"results/feature_importance_rf_{data_type}.png")
                    plt.close()
    
    print("Visualizations generated and saved to results directory.")

def generate_safe_shap_plots(models, data_dict, scaled_data):
    """Generate SHAP plots with error handling"""
    print("Generating SHAP plots with error handling...")
    
    # Only attempt SHAP for MLP models
    if 'mlp' in models:
        for data_type, model in models['mlp'].items():
            try:
                # Select appropriate test data
                if data_type == 'combined':
                    X_test_data = scaled_data['X_test_scaled']
                    feature_names = data_dict['feature_names']
                elif data_type == 'genomic':
                    X_test_data = scaled_data['X_genomic_test_scaled']
                    feature_names = data_dict['genomic_cols']
                elif data_type == 'proteomic':
                    X_test_data = scaled_data['X_proteomic_test_scaled']
                    feature_names = data_dict['proteomic_cols']
                elif data_type == 'metabolomic':
                    X_test_data = scaled_data['X_metabolomic_test_scaled']
                    feature_names = data_dict['metabolomic_cols']
                
                # Skip if no test data available
                if X_test_data.size == 0:
                    print(f"Skipping SHAP for MLP model on {data_type} data: No test data available")
                    continue
                
                # Use a small subset for SHAP analysis
                sample_size = min(10, X_test_data.shape[0])
                X_test_subset = X_test_data[:sample_size]
                
                # Create a background dataset for SHAP
                background_size = min(50, X_test_data.shape[0])
                background = X_test_data[:background_size]
                
                # Create SHAP explainer
                explainer = shap.KernelExplainer(model.predict_proba, background)
                
                # Calculate SHAP values
                shap_values = explainer.shap_values(X_test_subset)
                
                # Create SHAP summary plot
                plt.figure(figsize=(12, 8))
                # For binary classification, use the second class (index 1)
                if isinstance(shap_values, list) and len(shap_values) > 1:
                    shap_values_class = shap_values[1]
                else:
                    shap_values_class = shap_values
                
                # Ensure dimensions match
                if X_test_subset.shape[1] == shap_values_class.shape[1]:
                    shap.summary_plot(shap_values_class, X_test_subset, show=False)
                    plt.title(f'SHAP Summary Plot - MLP ({data_type.capitalize()} Data)')
                    plt.tight_layout()
                    plt.savefig(f"results/shap_summary_mlp_{data_type}.png")
                    plt.close()
                    print(f"Generated SHAP plot for MLP model on {data_type} data")
                else:
                    print(f"Dimension mismatch for SHAP plot on {data_type} data: {X_test_subset.shape[1]} vs {shap_values_class.shape[1]}")
                    
                    # Alternative: Create feature importance plot based on mean absolute SHAP values
                    mean_abs_shap = np.abs(shap_values_class).mean(0)
                    feature_importance = pd.DataFrame(list(zip(feature_names, mean_abs_shap)), 
                                                    columns=['feature', 'importance'])
                    feature_importance
(Content truncated due to size limit. Use line ranges to read in chunks)