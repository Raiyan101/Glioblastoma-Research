#!/usr/bin/env python3
"""
Model Performance Evaluation Script for GBM Research

This script performs a comprehensive evaluation of trained models for early detection
of Glioblastoma Multiforme (GBM) using multi-omics data. It analyzes which omics layer
(genomic, proteomic, or metabolomic) is most effective for early GBM detection.

Usage:
    python evaluate_performance_fixed.py

Output:
    - evaluation/performance_summary.md: Detailed performance analysis report
    - evaluation/omics_comparison.md: Comparative analysis of omics layers
    - evaluation/visualizations/: Directory containing comparative visualizations
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib

# Create output directories
os.makedirs("evaluation", exist_ok=True)
os.makedirs("evaluation/visualizations", exist_ok=True)

def load_results():
    """Load model evaluation results"""
    print("Loading model evaluation results...")
    
    try:
        # Load model comparison results
        comparison_df = pd.read_csv("results/model_comparison.csv")
        print(f"Loaded model comparison data with {len(comparison_df)} entries")
        
        # Load detailed model results
        with open("results/model_results.json", "r") as f:
            model_results = json.load(f)
        print("Loaded detailed model results")
        
        return comparison_df, model_results
    except Exception as e:
        print(f"Error loading results: {e}")
        return None, None

def analyze_model_performance(comparison_df):
    """Analyze overall model performance across all data types"""
    print("Analyzing overall model performance...")
    
    # Calculate average performance metrics for each model type
    # Only include numeric columns for mean calculation
    numeric_cols = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
    model_avg_performance = comparison_df.groupby('Model')[numeric_cols].mean().reset_index()
    
    # Rank models by AUC-ROC
    model_ranking = model_avg_performance.sort_values('AUC-ROC', ascending=False)
    
    # Create performance summary
    performance_summary = "# Model Performance Evaluation\n\n"
    performance_summary += f"*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
    performance_summary += "## Overall Model Performance\n\n"
    performance_summary += "The following table shows the average performance metrics for each model type across all omics layers:\n\n"
    performance_summary += model_avg_performance.to_markdown(index=False, floatfmt=".3f") + "\n\n"
    
    performance_summary += "## Model Ranking by AUC-ROC\n\n"
    performance_summary += "Models ranked by their average AUC-ROC score across all omics layers:\n\n"
    performance_summary += model_ranking[['Model', 'AUC-ROC']].to_markdown(index=False, floatfmt=".3f") + "\n\n"
    
    # Analyze best performing model for each data type
    performance_summary += "## Best Model for Each Omics Layer\n\n"
    
    for data_type in comparison_df['Data Type'].unique():
        data_type_df = comparison_df[comparison_df['Data Type'] == data_type]
        best_model = data_type_df.loc[data_type_df['AUC-ROC'].idxmax()]
        
        performance_summary += f"### {data_type.capitalize()} Data\n\n"
        performance_summary += f"Best model: **{best_model['Model']}**\n\n"
        performance_summary += "Performance metrics:\n\n"
        performance_summary += f"- Accuracy: {best_model['Accuracy']:.3f}\n"
        performance_summary += f"- Precision: {best_model['Precision']:.3f}\n"
        performance_summary += f"- Recall: {best_model['Recall']:.3f}\n"
        performance_summary += f"- F1 Score: {best_model['F1 Score']:.3f}\n"
        performance_summary += f"- AUC-ROC: {best_model['AUC-ROC']:.3f}\n\n"
    
    # Create visualizations
    # 1. Bar plot of average performance by model type
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Model', y='AUC-ROC', data=model_avg_performance)
    plt.title('Average AUC-ROC by Model Type')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("evaluation/visualizations/avg_auc_by_model.png")
    plt.close()
    
    # 2. Heatmap of model performance across metrics
    plt.figure(figsize=(14, 10))
    heatmap_data = model_avg_performance.set_index('Model')
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title('Model Performance Heatmap')
    plt.tight_layout()
    plt.savefig("evaluation/visualizations/model_performance_heatmap.png")
    plt.close()
    
    performance_summary += "## Performance Visualizations\n\n"
    performance_summary += "![Average AUC-ROC by Model Type](visualizations/avg_auc_by_model.png)\n\n"
    performance_summary += "![Model Performance Heatmap](visualizations/model_performance_heatmap.png)\n\n"
    
    return performance_summary, model_ranking

def compare_omics_layers(comparison_df):
    """Compare the effectiveness of different omics layers"""
    print("Comparing omics layers effectiveness...")
    
    # Calculate average performance metrics for each omics layer
    # Only include numeric columns for mean calculation
    numeric_cols = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
    omics_avg_performance = comparison_df.groupby('Data Type')[numeric_cols].mean().reset_index()
    
    # Rank omics layers by AUC-ROC
    omics_ranking = omics_avg_performance.sort_values('AUC-ROC', ascending=False)
    
    # Create comparison summary
    comparison_summary = "# Omics Layer Comparison for GBM Detection\n\n"
    comparison_summary += f"*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
    comparison_summary += "## Average Performance by Omics Layer\n\n"
    comparison_summary += "The following table shows the average performance metrics for each omics layer across all models:\n\n"
    comparison_summary += omics_avg_performance.to_markdown(index=False, floatfmt=".3f") + "\n\n"
    
    comparison_summary += "## Omics Layer Ranking by AUC-ROC\n\n"
    comparison_summary += "Omics layers ranked by their average AUC-ROC score across all models:\n\n"
    comparison_summary += omics_ranking[['Data Type', 'AUC-ROC']].to_markdown(index=False, floatfmt=".3f") + "\n\n"
    
    # Analyze best performing omics layer for each model type
    comparison_summary += "## Best Omics Layer for Each Model Type\n\n"
    
    for model_type in comparison_df['Model'].unique():
        model_df = comparison_df[comparison_df['Model'] == model_type]
        best_omics = model_df.loc[model_df['AUC-ROC'].idxmax()]
        
        comparison_summary += f"### {model_type.capitalize()}\n\n"
        comparison_summary += f"Best omics layer: **{best_omics['Data Type']}**\n\n"
        comparison_summary += "Performance metrics:\n\n"
        comparison_summary += f"- Accuracy: {best_omics['Accuracy']:.3f}\n"
        comparison_summary += f"- Precision: {best_omics['Precision']:.3f}\n"
        comparison_summary += f"- Recall: {best_omics['Recall']:.3f}\n"
        comparison_summary += f"- F1 Score: {best_omics['F1 Score']:.3f}\n"
        comparison_summary += f"- AUC-ROC: {best_omics['AUC-ROC']:.3f}\n\n"
    
    # Create visualizations
    # 1. Bar plot of average performance by omics layer
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Data Type', y='AUC-ROC', data=omics_avg_performance)
    plt.title('Average AUC-ROC by Omics Layer')
    plt.tight_layout()
    plt.savefig("evaluation/visualizations/avg_auc_by_omics.png")
    plt.close()
    
    # 2. Radar chart of omics layer performance
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
    
    # Filter out 'combined' data type for clearer comparison of individual omics layers
    omics_only = omics_avg_performance[omics_avg_performance['Data Type'] != 'combined']
    
    # Create radar chart
    plt.figure(figsize=(10, 8))
    
    # Number of variables
    N = len(metrics)
    
    # What will be the angle of each axis in the plot
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    # Initialize the plot
    ax = plt.subplot(111, polar=True)
    
    # Draw one axis per variable and add labels
    plt.xticks(angles[:-1], metrics)
    
    # Draw the performance of each omics layer
    for i, omics in enumerate(omics_only['Data Type']):
        values = omics_only[omics_only['Data Type'] == omics][metrics].values.flatten().tolist()
        values += values[:1]  # Close the loop
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=omics)
        ax.fill(angles, values, alpha=0.1)
    
    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.title('Omics Layer Performance Comparison')
    plt.savefig("evaluation/visualizations/omics_radar_chart.png")
    plt.close()
    
    # 3. Heatmap of omics layer performance across metrics
    plt.figure(figsize=(12, 8))
    heatmap_data = omics_avg_performance.set_index('Data Type')
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title('Omics Layer Performance Heatmap')
    plt.tight_layout()
    plt.savefig("evaluation/visualizations/omics_performance_heatmap.png")
    plt.close()
    
    comparison_summary += "## Omics Layer Visualizations\n\n"
    comparison_summary += "![Average AUC-ROC by Omics Layer](visualizations/avg_auc_by_omics.png)\n\n"
    comparison_summary += "![Omics Layer Performance Radar Chart](visualizations/omics_radar_chart.png)\n\n"
    comparison_summary += "![Omics Layer Performance Heatmap](visualizations/omics_performance_heatmap.png)\n\n"
    
    # Add statistical significance analysis
    comparison_summary += "## Statistical Analysis\n\n"
    
    # Perform ANOVA to test for significant differences between omics layers
    try:
        from scipy import stats
        
        # Prepare data for ANOVA
        omics_groups = []
        omics_names = []
        
        for omics in comparison_df['Data Type'].unique():
            if omics != 'combined':  # Exclude combined data for this analysis
                omics_data = comparison_df[comparison_df['Data Type'] == omics]['AUC-ROC'].values
                omics_groups.append(omics_data)
                omics_names.append(omics)
        
        # Perform one-way ANOVA
        f_stat, p_value = stats.f_oneway(*omics_groups)
        
        comparison_summary += "### One-way ANOVA Test\n\n"
        comparison_summary += f"F-statistic: {f_stat:.3f}\n\n"
        comparison_summary += f"p-value: {p_value:.3f}\n\n"
        
        if p_value < 0.05:
            comparison_summary += "**Result**: There is a statistically significant difference in performance between omics layers (p < 0.05).\n\n"
            
            # Perform post-hoc Tukey HSD test
            try:
                from statsmodels.stats.multicomp import pairwise_tukeyhsd
                
                # Prepare data for Tukey's test
                endog = []  # AUC-ROC values
                groups = []  # Corresponding omics layer labels
                
                for i, omics in enumerate(omics_names):
                    endog.extend(omics_groups[i])
                    groups.extend([omics] * len(omics_groups[i]))
                
                # Perform Tukey's test
                tukey = pairwise_tukeyhsd(endog=endog, groups=groups, alpha=0.05)
                
                comparison_summary += "### Tukey's HSD Post-hoc Test\n\n"
                comparison_summary += "```\n"
                comparison_summary += str(tukey)
                comparison_summary += "\n```\n\n"
                
                # Interpret results
                comparison_summary += "**Interpretation**:\n\n"
                
                # Extract pairwise comparisons with p < 0.05
                significant_pairs = []
                for i in range(len(tukey.pvalues)):
                    if tukey.pvalues[i] < 0.05:
                        pair = f"{tukey.groups_unique[tukey.data[i, 0]]} vs {tukey.groups_unique[tukey.data[i, 1]]}"
                        significant_pairs.append(pair)
                
                if significant_pairs:
                    comparison_summary += "Significant differences were found between the following pairs:\n\n"
                    for pair in significant_pairs:
                        comparison_summary += f"- {pair}\n"
                else:
                    comparison_summary += "No significant pairwise differences were found in the post-hoc analysis.\n"
                
            except Exception as e:
                comparison_summary += f"Note: Could not perform Tukey's HSD test due to: {str(e)}\n\n"
        else:
            comparison_summary += "**Result**: There is no statistically significant difference in performance between omics layers (p >= 0.05).\n\n"
    
    except Exception as e:
        comparison_summary += f"Note: Could not perform statistical analysis due to: {str(e)}\n\n"
    
    # Add conclusion
    comparison_summary += "## Conclusion\n\n"
    
    best_omics = omics_ranking.iloc[0]['Data Type']
    best_auc = omics_ranking.iloc[0]['AUC-ROC']
    
    comparison_summary += f"Based on the comprehensive evaluation of multiple machine learning models, the **{best_omics}** data appears to be the most effective for early detection of Glioblastoma Multiforme, with an average AUC-ROC of {best_auc:.3f} across all models.\n\n"
    
    if best_omics == 'combined':
        second_best = omics_ranking.iloc[1]['Data Type']
        second_best_auc = omics_ranking.iloc[1]['AUC-ROC']
        comparison_summary += f"Among individual omics layers, **{second_best}** data showed the highest predictive power with an average AUC-ROC of {second_best_auc:.3f}.\n\n"
    
    comparison_summary += "This analysis suggests that "
    
    if best_omics == 'combined':
        comparison_summary += "integrating multiple omics layers provides the most robust approach for early GBM detection, leveraging complementary information from different biological levels.\n\n"
    else:
        comparison_summary += f"focusing on {best_omics} data may be the most efficient approach for early GBM detection, potentially offering a more cost-effective and clinically applicable strategy compared to multi-omics integration.\n\n"
    
    comparison_summary += "Further validation with larger, independent datasets is recommended to confirm these findings and establish the clinical utility of the identified biomarkers.\n"
    
    return comparison_summary, omics_ranking

def main():
    """Main function to evaluate model performance and compare omics layers"""
    print("Starting model performance evaluation and omics layer comparison...")
    
    # Load results
    comparison_df, model_results = load_results()
    if comparison_df is None:
        print("Failed to load results. Exiting.")
        return
    
    # Analyze model performance
    performance_summary, model_ranking = analyze_model_performance(comparison_df)
    
    # Compare omics layers
    comparison_summary, omics_ranking = compare_omics_layers(comparison_df)
    
    # Save performance summary
    with open("evaluation/performance_summary.md", "w") as f:
        f.write(performance_summary)
    
    # Save omics comparison
    with open("evaluation/omics_comparison.md", "w") as f:
        f.write(comparison_summary)
    
    print("Model performance evaluation and omics layer comparison complete.")
    print("Results saved to evaluation directory.")

if __name__ == "__main__":
    main()
