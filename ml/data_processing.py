"""
Data processing pipeline for customer churn prediction.
"""
import os
import json
import pickle
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import hashlib

from app.core.logging import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """
    Handles data preprocessing for churn prediction.
    
    This class provides methods for:
    - Loading and validating data
    - Handling missing values
    - Encoding categorical variables
    - Scaling numerical features
    - Feature engineering
    """
    
    def __init__(self):
        """Initialize the data processor."""
        self.numerical_features = [
            'age', 'tenure', 'monthly_charges', 'total_charges',
            'num_services', 'support_tickets', 'days_since_last_login'
        ]
        
        self.categorical_features = [
            'gender', 'senior_citizen', 'partner', 'dependents',
            'phone_service', 'multiple_lines', 'internet_service',
            'online_security', 'online_backup', 'device_protection',
            'tech_support', 'streaming_tv', 'streaming_movies',
            'contract', 'paperless_billing', 'payment_method'
        ]
        
        self.target_column = 'churn'
        
        # Initialize preprocessors
        self.numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        self.categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', self.numerical_transformer, self.numerical_features),
                ('cat', self.categorical_transformer, self.categorical_features)
            ]
        )
        
        self.feature_names = None
        self.is_fitted = False
    
    def validate_data_schema(self, df: pd.DataFrame) -> bool:
        """
        Validate that the dataframe has the expected schema.
        
        Args:
            df: Input dataframe
            
        Returns:
            bool: True if schema is valid
            
        Raises:
            ValueError: If schema is invalid
        """
        required_columns = set(self.numerical_features + self.categorical_features)
        actual_columns = set(df.columns)
        
        missing_columns = required_columns - actual_columns
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        extra_columns = actual_columns - required_columns - {self.target_column}
        if extra_columns:
            logger.warning(f"Extra columns found: {extra_columns}")
        
        return True
    
    def detect_outliers(self, df: pd.DataFrame) -> Dict[str, List[int]]:
        """
        Detect outliers in numerical features using IQR method.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dict[str, List[int]]: Dictionary mapping feature names to outlier indices
        """
        outliers = {}
        
        for feature in self.numerical_features:
            if feature in df.columns:
                Q1 = df[feature].quantile(0.25)
                Q3 = df[feature].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outlier_indices = df[
                    (df[feature] < lower_bound) | (df[feature] > upper_bound)
                ].index.tolist()
                
                outliers[feature] = outlier_indices
                
                if outlier_indices:
                    logger.info(f"Found {len(outlier_indices)} outliers in {feature}")
        
        return outliers
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'clip') -> pd.DataFrame:
        """
        Handle outliers in numerical features.
        
        Args:
            df: Input dataframe
            method: Method to handle outliers ('clip', 'remove', 'transform')
            
        Returns:
            pd.DataFrame: Dataframe with outliers handled
        """
        df_clean = df.copy()
        
        for feature in self.numerical_features:
            if feature in df.columns:
                Q1 = df[feature].quantile(0.25)
                Q3 = df[feature].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                if method == 'clip':
                    df_clean[feature] = df_clean[feature].clip(lower_bound, upper_bound)
                elif method == 'remove':
                    df_clean = df_clean[
                        (df_clean[feature] >= lower_bound) & 
                        (df_clean[feature] <= upper_bound)
                    ]
                elif method == 'transform':
                    # Apply log transformation for positive values
                    if (df_clean[feature] > 0).all():
                        df_clean[feature] = np.log1p(df_clean[feature])
        
        return df_clean
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create new features from existing ones.
        
        Args:
            df: Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with engineered features
        """
        df_engineered = df.copy()
        
        # Average monthly charges
        if 'total_charges' in df.columns and 'tenure' in df.columns:
            df_engineered['avg_monthly_charges'] = np.where(
                df_engineered['tenure'] > 0,
                df_engineered['total_charges'] / df_engineered['tenure'],
                df_engineered['monthly_charges']
            )
            self.numerical_features.append('avg_monthly_charges')
        
        # Service usage ratio
        if 'num_services' in df.columns:
            df_engineered['service_usage_ratio'] = df_engineered['num_services'] / 8.0  # Assuming max 8 services
            self.numerical_features.append('service_usage_ratio')
        
        # High value customer indicator
        if 'monthly_charges' in df.columns:
            df_engineered['high_value_customer'] = (
                df_engineered['monthly_charges'] > df_engineered['monthly_charges'].quantile(0.75)
            ).astype(int)
            self.categorical_features.append('high_value_customer')
        
        # Loyalty segments
        if 'tenure' in df.columns:
            def get_loyalty_segment(tenure):
                if tenure <= 12:
                    return 'new'
                elif tenure <= 24:
                    return 'developing'
                elif tenure <= 48:
                    return 'mature'
                else:
                    return 'loyal'
            
            df_engineered['loyalty_segment'] = df_engineered['tenure'].apply(get_loyalty_segment)
            self.categorical_features.append('loyalty_segment')
        
        return df_engineered
    
    def fit(self, df: pd.DataFrame) -> 'DataProcessor':
        """
        Fit the preprocessor on the training data.
        
        Args:
            df: Training dataframe
            
        Returns:
            DataProcessor: Fitted preprocessor
        """
        logger.info("Fitting data preprocessor")
        
        # Validate schema
        self.validate_data_schema(df)
        
        # Handle outliers
        df_clean = self.handle_outliers(df, method='clip')
        
        # Feature engineering
        df_engineered = self.engineer_features(df_clean)
        
        # Fit preprocessor
        X = df_engineered[self.numerical_features + self.categorical_features]
        self.preprocessor.fit(X)
        
        # Store feature names
        self._store_feature_names()
        
        self.is_fitted = True
        logger.info("Data preprocessor fitted successfully")
        
        return self
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform the data using fitted preprocessor.
        
        Args:
            df: Input dataframe
            
        Returns:
            np.ndarray: Transformed features
            
        Raises:
            ValueError: If preprocessor is not fitted
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Validate schema
        self.validate_data_schema(df)
        
        # Handle outliers
        df_clean = self.handle_outliers(df, method='clip')
        
        # Feature engineering
        df_engineered = self.engineer_features(df_clean)
        
        # Transform
        X = df_engineered[self.numerical_features + self.categorical_features]
        X_transformed = self.preprocessor.transform(X)
        
        return X_transformed
    
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit preprocessor and transform data in one step.
        
        Args:
            df: Input dataframe
            
        Returns:
            np.ndarray: Transformed features
        """
        return self.fit(df).transform(df)
    
    def _store_feature_names(self) -> None:
        """Store the feature names after fitting."""
        feature_names = []
        
        # Numerical feature names
        feature_names.extend(self.numerical_features)
        
        # Categorical feature names (one-hot encoded)
        cat_transformer = self.preprocessor.named_transformers_['cat']
        if hasattr(cat_transformer, 'named_steps'):
            onehot_encoder = cat_transformer.named_steps['onehot']
            if hasattr(onehot_encoder, 'get_feature_names_out'):
                cat_feature_names = onehot_encoder.get_feature_names_out(self.categorical_features)
                feature_names.extend(cat_feature_names)
        
        self.feature_names = feature_names
        logger.info(f"Stored {len(feature_names)} feature names")
    
    def get_feature_names(self) -> List[str]:
        """
        Get the feature names after transformation.
        
        Returns:
            List[str]: Feature names
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first")
        return self.feature_names.copy()
    
    def save_preprocessor(self, filepath: str) -> None:
        """
        Save the fitted preprocessor to disk.
        
        Args:
            filepath: Path to save the preprocessor
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before saving")
        
        preprocessor_data = {
            'preprocessor': self.preprocessor,
            'feature_names': self.feature_names,
            'numerical_features': self.numerical_features,
            'categorical_features': self.categorical_features,
            'is_fitted': self.is_fitted
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_data, f)
        
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str) -> 'DataProcessor':
        """
        Load a fitted preprocessor from disk.
        
        Args:
            filepath: Path to the saved preprocessor
            
        Returns:
            DataProcessor: Loaded preprocessor
        """
        with open(filepath, 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        self.preprocessor = preprocessor_data['preprocessor']
        self.feature_names = preprocessor_data['feature_names']
        self.numerical_features = preprocessor_data['numerical_features']
        self.categorical_features = preprocessor_data['categorical_features']
        self.is_fitted = preprocessor_data['is_fitted']
        
        logger.info(f"Preprocessor loaded from {filepath}")
        return self
    
    def get_data_hash(self, df: pd.DataFrame) -> str:
        """
        Generate a hash of the dataframe for data versioning.
        
        Args:
            df: Input dataframe
            
        Returns:
            str: SHA-256 hash of the data
        """
        # Convert dataframe to string representation
        data_str = df.to_string()
        return hashlib.sha256(data_str.encode()).hexdigest()
    
    def prepare_train_test_split(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2, 
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare train-test split with preprocessing.
        
        Args:
            df: Input dataframe
            test_size: Proportion of data for testing
            random_state: Random seed
            
        Returns:
            Tuple containing X_train, X_test, y_train, y_test
        """
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in data")
        
        # Split data
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df[self.target_column]
        )
        
        # Preprocess
        X_train = self.fit(train_df).transform(train_df)
        X_test = self.transform(test_df)
        
        y_train = train_df[self.target_column].values
        y_test = test_df[self.target_column].values
        
        logger.info(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test
