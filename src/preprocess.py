import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_features(features):
    """
    Standardizes input features. 
    In a real scenario, you'd load the scaler used during training.
    """
    scaler = StandardScaler()
    
    # Reshape and scale
    features_scaled = scaler.fit_transform(np.array(features).reshape(1, -1))
    
    return features_scaled