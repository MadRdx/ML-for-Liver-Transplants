# Deep Transplant - Predicting Survival and Cancer Recurrence in Liver Transplants

## Directory and File Structure

### Root Directory Files

`/environment.yml`: Conda environment configuration file.

`/index.html`: HTML presentation of the project proposal.

`/proposal.html`: Original project proposal document in HTML format.

`/Midterm_Report.docx`: Microsoft Word document containing the midterm progress report.

`/image.png`: Gantt chart visualization showing project timeline and milestones.

`/.gitignore`: Git configuration file specifying files and directories to exclude from version control.

### Jupyter Notebooks

`/HCC_Reccurrence_Prediction.ipynb`: Main notebook implementing the complete HCC recurrence prediction pipeline including data preprocessing, feature selection, model training, and evaluation.

`/Graft_Failure_Feature_Selector.ipynb`: Notebook implementing ensemble feature selection and model training for graft failure prediction, including data preprocessing, feature importance analysis, and performance evaluation.

`/split_data_for_MP.ipynb`: Utility notebook for splitting and preparing datasets for multiprocessing and parallel model training.

`/recordbased_integer_hcc.ipynb`: Hyperdimensional Computing (HDC) implementation for HCC recurrence prediction using record-based bipolar encoding.

`/recordbased_integer_mortality_pred.ipynb`: HDC implementation for mortality prediction using record-based bipolar encoding.

`/recordbased_integer_graft_failure.ipynb`: HDC implementation for graft failure prediction using record-based bipolar encoding.

### Source Code Directory

`/src/`: Main source code directory containing all Python modules for data processing and modeling

`/src/data_prep/`: Data preprocessing and transformation scripts

`/src/data_prep/convert_dat_htm_to_csv.py`: Converts OPTN .dat and .htm files to CSV format for analysis

`/src/data_prep/de_encode_source_data.py`: Decodes categorical variables from numeric codes to descriptive string values using the data encodings lookup file

`/src/Models/`: Machine learning model implementations

`/src/Models/hcc_feature_selector.py`: Ensemble feature selection class combining supervised (Random Forest, Gradient Boosting) and unsupervised (PCA, Feature Agglomeration, Variance Threshold) methods to select optimal features for HCC prediction

### Data Directory

`/data/`: Main data storage directory containing raw, processed, and cleaned datasets

`/data/data_encodings.csv`: Lookup table mapping numeric codes to descriptive categorical values for OPTN variables

`/data/delimited_data/`: Original OPTN data files in .dat and .htm format organized by organ type

`/data/delimited_data/Deceased_Donor/`: Deceased donor data files

`/data/delimited_data/Intestine/`: Intestine transplant data files

`/data/delimited_data/Kidney_Pancreas/`: Kidney and pancreas transplant data files

`/data/delimited_data/Liver/`: Liver transplant data files (primary focus)

`/data/delimited_data/Living_Donor/`: Living donor data files

`/data/delimited_data/Thoracic/`: Heart and lung transplant data files

`/data/delimited_data/VCA/`: Vascularized composite allograft data files

`/data/csv_data/`: Converted CSV versions of the delimited data files

`/data/csv_data/Deceased_Donor/`: Deceased donor CSV files

`/data/csv_data/Intestine/`: Intestine transplant CSV files

`/data/csv_data/Liver/`: Liver transplant CSV files including LIVER_DATA.csv, LIVER_EXPLANT_DATA.csv, LIVER_MALIG_FOLLOWUP_DATA.csv, and LIVER_IMMUNO_DISCHARGE_DATA.csv

`/data/csv_data/Living_Donor/`: Living donor CSV files

`/data/csv_data/VCA/`: VCA transplant CSV files

`/data/cleaned_data/`: Processed and cleaned datasets ready for modeling

`/data/cleaned_data/Liver/`: Cleaned liver transplant datasets including merged files, decoded categorical variables, and feature selection results

`/data/cleaned_data/Liver/LIVER_DATA_MERGED.csv`: Merged dataset combining LIVER_DATA with explant pathology, immunosuppression, and malignancy follow-up data

`/data/cleaned_data/Liver/hcc_feature_selection_results.csv`: Results from the ensemble feature selection pipeline showing selected features and their importance scores

`/data/cleaned_data/Liver/hcc_model_evaluation_results.csv`: Model performance metrics (Accuracy, Precision, Recall, F1-Score, AUC-ROC) for all trained models

`/data/cleaned_data/Liver/hcc_feature_importance.csv`: Feature importance rankings from XGBoost, Random Forest, and Gradient Boosting models

`/data/cleaned_data/Liver/hcc_model_performance_comparison.png`: Visualization comparing all model performance metrics

`/data/cleaned_data/Liver/baseline_vs_models_comparison.png`: Chart comparing trained models against random baseline performance

`/data/cleaned_data/Liver/hcc_roc_curves.png`: ROC curves for all models showing discriminative ability

`/data/dictionaries/`: OPTN data dictionaries describing variable definitions and coding schemes

`/data/dictionaries/DECEASED_DONOR_DATA_dictionary.csv`: Variable definitions for deceased donor data

`/data/dictionaries/LIVER_DATA_dictionary.csv`: Variable definitions for liver transplant recipient data

`/data/dictionaries/LIVER_EXPLANT_DATA_dictionary.csv`: Variable definitions for liver explant pathology data

`/data/dictionaries/LIVER_FOLLOWUP_DATA_dictionary.csv`: Variable definitions for liver transplant follow-up data

`/data/dictionaries/LIVER_IMMUNO_DISCHARGE_DATA_dictionary.csv`: Variable definitions for immunosuppression at discharge

`/data/dictionaries/LIVER_MALIG_FOLLOWUP_DATA_dictionary.csv`: Variable definitions for malignancy follow-up data

### Assets Directory

`/assets/`: Images and figures used in the midterm report and presentations

`/assets/Figure1.png`: Overview diagram of Hyperdimensional Computing (HDC) architecture

`/assets/Figure2.png`: Comprehensive performance metrics comparison for HCC recurrence prediction models

`/assets/Figure3.jpg`: Balanced t-SNE visualization showing class overlap in HCC recurrence data

`/assets/Figure4.png`: Comparison of key metrics between implemented models and randomized baseline

`/assets/Figure5.png`: Top 20 feature importance rankings across three tree-based models

`/assets/Figure6.png`: HDC model accuracy comparison across all three prediction tasks

`/assets/Figure7.png`: Project Gantt chart showing timeline and team member contributions

## Technologies Used

- Python 3.x
- scikit-learn
- XGBoost
- pandas, numpy
- matplotlib, seaborn
- Jupyter Notebook

## Data Source

Data obtained from the Organ Procurement and Transplantation Network (OPTN) via UNOS. Due to Data Usage Agreement, raw data cannot be shared publicly.

## Project Team

CS 7641 Machine Learning - Group 49
- Madhav
- Shourya
- Vikas
- Pranav
- Madhur

## License

This project uses restricted medical data under OPTN/UNOS Data Usage Agreement. Code is available for academic purposes only.
