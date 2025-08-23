# Model Performance Evaluation

*Generated on: 2025-05-20 09:47:14*

## Overall Model Performance

The following table shows the average performance metrics for each model type across all omics layers:

| Model             |   Accuracy |   Precision |   Recall |   F1 Score |   AUC-ROC |
|:------------------|-----------:|------------:|---------:|-----------:|----------:|
| decision_tree     |      0.766 |       0.855 |    0.865 |      0.858 |     0.599 |
| gradient_boosting |      0.766 |       0.836 |    0.885 |      0.855 |     0.500 |
| mlp               |      0.828 |       0.837 |    0.981 |      0.903 |     0.615 |
| random_forest     |      0.812 |       0.812 |    1.000 |      0.897 |     0.413 |
| svm               |      0.781 |       0.840 |    0.904 |      0.869 |     0.545 |

## Model Ranking by AUC-ROC

Models ranked by their average AUC-ROC score across all omics layers:

| Model             |   AUC-ROC |
|:------------------|----------:|
| mlp               |     0.615 |
| decision_tree     |     0.599 |
| svm               |     0.545 |
| gradient_boosting |     0.500 |
| random_forest     |     0.413 |

## Best Model for Each Omics Layer

### Combined Data

Best model: **decision_tree**

Performance metrics:

- Accuracy: 0.688
- Precision: 0.833
- Recall: 0.769
- F1 Score: 0.800
- AUC-ROC: 0.551

### Genomic Data

Best model: **mlp**

Performance metrics:

- Accuracy: 0.812
- Precision: 0.857
- Recall: 0.923
- F1 Score: 0.889
- AUC-ROC: 0.949

### Proteomic Data

Best model: **decision_tree**

Performance metrics:

- Accuracy: 0.938
- Precision: 1.000
- Recall: 0.923
- F1 Score: 0.960
- AUC-ROC: 0.962

### Metabolomic Data

Best model: **mlp**

Performance metrics:

- Accuracy: 0.812
- Precision: 0.812
- Recall: 1.000
- F1 Score: 0.897
- AUC-ROC: 0.538

## Performance Visualizations

![Average AUC-ROC by Model Type](visualizations/avg_auc_by_model.png)

![Model Performance Heatmap](visualizations/model_performance_heatmap.png)

