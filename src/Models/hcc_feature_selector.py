"""
HCC Feature Selector
====================
Streamlined feature selection module for HCC recurrence prediction.
Implements 2 supervised + 2 unsupervised methods for efficient feature selection.
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import FeatureAgglomeration
import warnings
warnings.filterwarnings('ignore')


class HCCFeatureSelector:
    """
    Streamlined feature selection for HCC recurrence prediction
    Uses 2 supervised + 2 unsupervised methods
    """
    
    def __init__(self, n_features=50):
        """
        Initialize feature selector
        
        Args:
            n_features (int): Target number of features to select
        """
        self.n_features = n_features
        self.selected_features = {}
        self.feature_scores = {}
        
    def remove_low_variance(self, X, threshold=0.01):
        """
        Remove features with low variance (Unsupervised - Method 1)
        """
        print(f"\nUnsupervised Method 1: Variance Threshold (threshold={threshold})")
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X)
        
        selected = X.columns[selector.get_support()].tolist()
        removed = X.columns[~selector.get_support()].tolist()
        
        print(f"Features kept: {len(selected)}")
        print(f"Features removed: {len(removed)}")
        
        self.selected_features['variance'] = selected
        return selected
    
    def model_based_selection(self, X, y, method='random_forest', threshold='median'):
        """
        Model-based feature selection using feature importances (Supervised)
        """
        method_num = 1 if method == 'random_forest' else 2
        print(f"\nSupervised Method {method_num}: {method.replace('_', ' ').title()} Feature Importance")
        
        if method == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        else:  # gradient_boosting
            model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        
        model.fit(X, y)
        
        selector = SelectFromModel(model, threshold=threshold, prefit=True)
        selected = X.columns[selector.get_support()].tolist()
        
        # Get feature importances
        importances = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"Features selected: {len(selected)}")
        
        self.feature_scores[f'model_{method}'] = importances
        self.selected_features[f'model_{method}'] = selected
        return selected
    
    def pca_based_selection(self, X, y, n_components=0.95, top_n=50):
        """
        PCA-based feature selection (Unsupervised - Method 2)
        Select features with highest loadings on principal components
        """
        print(f"\nUnsupervised Method 2: PCA-Based Feature Selection (variance={n_components})")
        
        # Apply PCA
        if n_components < 1:
            pca = PCA(n_components=n_components, random_state=42)
        else:
            pca = PCA(n_components=min(int(n_components), X.shape[1]), random_state=42)
        
        pca.fit(X)
        
        # Get absolute loadings for each feature
        loadings = np.abs(pca.components_)
        
        # Calculate feature importance as sum of absolute loadings across all components
        # weighted by explained variance
        feature_importance = np.sum(loadings.T * pca.explained_variance_ratio_, axis=1)
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'pca_importance': feature_importance
        }).sort_values('pca_importance', ascending=False)
        
        selected = importance_df.head(top_n)['feature'].tolist()
        
        print(f"PCA components: {pca.n_components_}")
        print(f"Features selected: {len(selected)}")
        
        self.selected_features['pca'] = selected
        self.feature_scores['pca'] = importance_df
        return selected
    
    def feature_agglomeration_selection(self, X, y, n_clusters=50):
        """
        Feature agglomeration clustering (Unsupervised - Method 3)
        Groups similar features and selects representative features
        """
        print(f"\nUnsupervised Method 3: Feature Agglomeration (n_clusters={n_clusters})")
        
        # Apply feature agglomeration
        agglo = FeatureAgglomeration(n_clusters=min(n_clusters, X.shape[1]))
        agglo.fit(X)
        
        # For each cluster, select the feature closest to cluster center
        selected = []
        for cluster_id in range(agglo.n_clusters_):
            # Get features in this cluster
            cluster_features = X.columns[agglo.labels_ == cluster_id].tolist()
            
            if len(cluster_features) > 0:
                # Select feature with highest variance (most informative)
                feature_vars = X[cluster_features].var()
                best_feature = feature_vars.idxmax()
                selected.append(best_feature)
        
        print(f"Clusters created: {agglo.n_clusters_}")
        print(f"Features selected: {len(selected)}")
        
        self.selected_features['agglomeration'] = selected
        return selected
    
    def ensemble_selection(self, X, y, top_n=50):
        """
        Ensemble feature selection combining all methods
        """
        print(f"\nEnsemble Feature Selection (top {top_n} features)")
        
        # Count feature appearances across all methods
        feature_counts = {}
        for method, features in self.selected_features.items():
            for feature in features:
                feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        # Sort by count
        ensemble_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)
        
        print(f"Total unique features selected: {len(ensemble_features)}")
        
        # Select top N features
        final_features = [f for f, c in ensemble_features[:top_n]]
        
        print(f"\nFinal {len(final_features)} features selected")
        
        return final_features, ensemble_features
    
    def run_all_methods(self, X, y, final_n_features=50, include_unsupervised=True):
        """
        Run streamlined feature selection methods (2 supervised + 2 unsupervised)
        
        Args:
            X: Feature matrix
            y: Target variable
            final_n_features: Number of final features to select
            include_unsupervised: Whether to include unsupervised methods
        """
        print("Streamlined Feature Selection: 2 Supervised + 2 Unsupervised Methods")
        
        # Clear previous results
        self.selected_features = {}
        self.feature_scores = {}
        
        # UNSUPERVISED METHOD 1: Variance Threshold (Baseline filter)
        print("\nUNSUPERVISED METHODS")
        var_features = self.remove_low_variance(X, threshold=0.01)
        X_var = X[var_features]
        
        # SUPERVISED METHODS
        print("\nSUPERVISED METHODS")
        rf_features = self.model_based_selection(X_var, y, method='random_forest', threshold='median')
        
        # SUPERVISED METHOD 2: Gradient Boosting
        gb_features = self.model_based_selection(X_var, y, method='gradient_boosting', threshold='median')
        
        # Additional UNSUPERVISED METHODS
        if include_unsupervised:
            print("\nADDITIONAL UNSUPERVISED METHODS")
            
            # UNSUPERVISED METHOD 2: PCA-based
            pca_features = self.pca_based_selection(X_var, y, n_components=0.95, top_n=50)
            
            # UNSUPERVISED METHOD 3: Feature Agglomeration
            agglo_features = self.feature_agglomeration_selection(X_var, y, n_clusters=50)
        
        # Ensemble Selection
        final_features, all_features = self.ensemble_selection(X_var, y, top_n=final_n_features)
        
        
        return final_features, all_features
