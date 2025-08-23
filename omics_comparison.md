# Omics Layer Comparison for GBM Detection

*Generated on: 2025-05-20 09:47:15*

## Average Performance by Omics Layer

The following table shows the average performance metrics for each omics layer across all models:

| Data Type   |   Accuracy |   Precision |   Recall |   F1 Score |   AUC-ROC |
|:------------|-----------:|------------:|---------:|-----------:|----------:|
| combined    |      0.762 |       0.821 |    0.908 |      0.859 |     0.446 |
| genomic     |      0.775 |       0.840 |    0.892 |      0.863 |     0.546 |
| metabolomic |      0.787 |       0.807 |    0.969 |      0.881 |     0.454 |
| proteomic   |      0.838 |       0.876 |    0.938 |      0.903 |     0.692 |

## Omics Layer Ranking by AUC-ROC

Omics layers ranked by their average AUC-ROC score across all models:

| Data Type   |   AUC-ROC |
|:------------|----------:|
| proteomic   |     0.692 |
| genomic     |     0.546 |
| metabolomic |     0.454 |
| combined    |     0.446 |

## Best Omics Layer for Each Model Type

### Random_forest

Best omics layer: **combined**

Performance metrics:

- Accuracy: 0.812
- Precision: 0.812
- Recall: 1.000
- F1 Score: 0.897
- AUC-ROC: 0.500

### Svm

Best omics layer: **genomic**

Performance metrics:

- Accuracy: 0.938
- Precision: 0.929
- Recall: 1.000
- F1 Score: 0.963
- AUC-ROC: 0.667

### Mlp

Best omics layer: **genomic**

Performance metrics:

- Accuracy: 0.812
- Precision: 0.857
- Recall: 0.923
- F1 Score: 0.889
- AUC-ROC: 0.949

### Gradient_boosting

Best omics layer: **proteomic**

Performance metrics:

- Accuracy: 0.875
- Precision: 0.867
- Recall: 1.000
- F1 Score: 0.929
- AUC-ROC: 0.744

### Decision_tree

Best omics layer: **proteomic**

Performance metrics:

- Accuracy: 0.938
- Precision: 1.000
- Recall: 0.923
- F1 Score: 0.960
- AUC-ROC: 0.962

## Omics Layer Visualizations

![Average AUC-ROC by Omics Layer](visualizations/avg_auc_by_omics.png)

![Omics Layer Performance Radar Chart](visualizations/omics_radar_chart.png)

![Omics Layer Performance Heatmap](visualizations/omics_performance_heatmap.png)

## Statistical Analysis

### One-way ANOVA Test

F-statistic: 1.747

p-value: 0.216

**Result**: There is no statistically significant difference in performance between omics layers (p >= 0.05).

## Conclusion

Based on the comprehensive evaluation of multiple machine learning models, the **proteomic** data appears to be the most effective for early detection of Glioblastoma Multiforme, with an average AUC-ROC of 0.692 across all models.

This analysis suggests that focusing on proteomic data may be the most efficient approach for early GBM detection, potentially offering a more cost-effective and clinically applicable strategy compared to multi-omics integration.

Further validation with larger, independent datasets is recommended to confirm these findings and establish the clinical utility of the identified biomarkers.
