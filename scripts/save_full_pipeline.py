#!/usr/bin/env python3
"""
Save complete classification pipeline including LDA transformer
"""

import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def main():
    data_dir = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data')
    
    # Load raw features and labels
    features_raw = np.load(os.path.join(data_dir, 'features_raw.npy'))
    labels = np.load(os.path.join(data_dir, 'labels.npy'))
    
    # Load trained model
    with open(os.path.join(data_dir, 'terrain_classifier_model.pkl'), 'rb') as f:
        model_data = pickle.load(f)
    
    print("Creating full pipeline...")
    
    # Recreate the preprocessing pipeline
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_raw)
    
    lda = LinearDiscriminantAnalysis(n_components=3)
    lda.fit(features_scaled, labels)
    
    # Save complete pipeline
    full_pipeline = {
        'scaler': scaler,
        'lda': lda,
        'svm_model': model_data['svm_model'],
        'label_encoder': model_data['label_encoder']
    }
    
    pipeline_path = os.path.join(data_dir, 'terrain_classifier_pipeline.pkl')
    with open(pipeline_path, 'wb') as f:
        pickle.dump(full_pipeline, f)
    
    print(f"✓ Complete pipeline saved to: {pipeline_path}")
    print("  Components: Scaler → LDA → SVM")

if __name__ == '__main__':
    main()
