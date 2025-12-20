# An Interpretable Machine Learning Framework for Aqueous and Organic Solubility Prediction

## Abstract

Solubility of a chemical compound is highly dependent on both its molecular structure and the experimental conditions at which the solubility is measured, which makes it a challenging task to accurately predict solubility across aqueous and organic media. In this study, an interpretable machine learning framework was developed for predicting the solubility using large-scale curated datasets, including AqSolDB, BigSolDB, and BigSolDB 2.0. CatBoost models were trained and extensively validated using five-fold cross-validation, with scaffold-based splitting for aqueous solubility and cold solute–solvent pair splitting for organic solubility. A systematic feature selection strategy and hyperparameter tuning were conducted to optimize the models, thereby enhancing the solubility predictions. The optimized models perform strongly and reliably across cross-validation, external testing, and final evaluations. SHAP analyses offer chemically significant insights, demonstrating that organic solubility is primarily influenced by solvent nature, temperature, and molecular topology, whereas aqueous solubility is mostly controlled by polarity and hydrogen-bonding characteristics.  The consistency of results across datasets demonstrates the robustness and transferability of the learnt structure–property relationships and the applicability of the proposed approach for real-world solubility prediction tasks. 

![Alt text](Graph_abs_solubility.png "SOL")

## Requirements

numpy >= 1.20.0  
pandas >= 1.2.4  
scikit-learn >= 0.24.2  
catboost >= 1.0.0  
optuna >= 2.10.0  
matplotlib >= 3.2.2  
seaborn >= 0.11.1  
shap >= 0.40.0  
rdkit >= 2021.09.1  
tdc >= 0.4.0

## File organization

```
└── 📁Sol
    └── 📁code
        ├── cb_coldSplit_BigSolDB.ipynb
        ├── cb_coldSplit_BigSolDB2.ipynb
        ├── cb_tdc_AqSolDB.ipynb
        ├── data.py
        ├── Final_model_AqSolDB.ipynb
        ├── final_model_bigsol.ipynb
        ├── final_model_bigsol2.ipynb
        ├── result_analysis_aqsoldb.ipynb
        ├── result_analysis_bigsol.ipynb
        ├── solubility_cb_ExtPredictions_final.csv
    └── 📁Datasets
        ├── AqSolDB.csv
        ├── BigSolDB.csv
        ├── BigSolDBv2.0.csv
        ├── Ext_solubility.csv
    ├── Graph_abs_solubility.jpg
    └── redme.md
```