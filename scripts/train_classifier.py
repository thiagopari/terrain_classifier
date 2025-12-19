#!/usr/bin/env python3
"""
SVM Classifier Training for Terrain Classification
Uses concepts from EECE 5644: SVM, cross-validation, model evaluation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os

class TerrainClassifier:
    def __init__(self):
        self.svm_model = None
        self.label_encoder = LabelEncoder()
        
    def train(self, X_train, y_train, use_grid_search=True):
        """
        Train SVM classifier with hyperparameter tuning
        """
        print("\nTraining SVM classifier...")
        
        # Encode labels to integers
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        if use_grid_search:
            print("Performing grid search for hyperparameters...")
            
            # Define parameter grid (from EECE 5644 - SVM hyperparameters)
            param_grid = {
                'C': [0.1, 1, 10, 100],           # Regularization parameter
                'gamma': ['scale', 0.001, 0.01, 0.1, 1],  # Kernel coefficient
                'kernel': ['rbf', 'linear']       # Kernel type
            }
            
            # Grid search with cross-validation
            grid_search = GridSearchCV(
                SVC(), 
                param_grid, 
                cv=5,                    # 5-fold cross-validation
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train_encoded)
            
            self.svm_model = grid_search.best_estimator_
            
            print(f"\n✓ Best hyperparameters found:")
            print(f"  C: {grid_search.best_params_['C']}")
            print(f"  gamma: {grid_search.best_params_['gamma']}")
            print(f"  kernel: {grid_search.best_params_['kernel']}")
            print(f"  Best CV score: {grid_search.best_score_:.4f}")
            
        else:
            # Train with default parameters
            self.svm_model = SVC(kernel='rbf', C=10, gamma='scale')
            self.svm_model.fit(X_train, y_train_encoded)
            print("✓ SVM trained with default parameters")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate classifier performance
        """
        print("\nEvaluating classifier...")
        
        # Encode test labels
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Predictions
        y_pred = self.svm_model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test_encoded, y_pred)
        print(f"✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test_encoded, 
            y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        # Confusion matrix
        cm = confusion_matrix(y_test_encoded, y_pred)
        
        return accuracy, cm, y_pred
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform k-fold cross-validation
        """
        print(f"\nPerforming {cv}-fold cross-validation...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            self.svm_model, 
            X, 
            y_encoded, 
            cv=cv, 
            scoring='accuracy'
        )
        
        print(f"✓ Cross-validation scores: {cv_scores}")
        print(f"  Mean accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return cv_scores
    
    def save_model(self, filepath):
        """
        Save trained model to disk
        """
        model_data = {
            'svm_model': self.svm_model,
            'label_encoder': self.label_encoder
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\n✓ Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model from disk
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.svm_model = model_data['svm_model']
        self.label_encoder = model_data['label_encoder']
        
        print(f"✓ Model loaded from: {filepath}")
    
    def predict(self, X):
        """
        Predict terrain class for new data
        """
        predictions_encoded = self.svm_model.predict(X)
        predictions = self.label_encoder.inverse_transform(predictions_encoded)
        return predictions


def plot_confusion_matrix(cm, class_names, save_path=None):
    """
    Plot confusion matrix
    """
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_normalized, 
        annot=True, 
        fmt='.2%', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Percentage'}
    )
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_decision_boundary_2d(X, y, classifier, save_path=None):
    """
    Plot decision boundary in 2D LDA space
    """
    # Only use first 2 LDA components for visualization
    X_2d = X[:, :2]
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Create mesh
    h = 0.5  # Step size in the mesh
    x_min, x_max = X_2d[:, 0].min() - 5, X_2d[:, 0].max() + 5
    y_min, y_max = X_2d[:, 1].min() - 5, X_2d[:, 1].max() + 5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predict for each point in mesh (need to pad with zeros for 3rd dimension)
    mesh_points = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.ravel().shape[0])]
    Z = classifier.svm_model.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot
    plt.figure(figsize=(12, 9))
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    
    # Plot data points
    colors = {'asphalt': 'gray', 'grass': 'green', 'gravel': 'brown', 'tile': 'orange'}
    for terrain in np.unique(y):
        mask = y == terrain
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                   label=terrain.capitalize(), 
                   color=colors.get(terrain, 'blue'),
                   edgecolors='black',
                   s=50,
                   alpha=0.7)
    
    plt.xlabel('LDA Component 1', fontsize=12)
    plt.ylabel('LDA Component 2', fontsize=12)
    plt.title('SVM Decision Boundaries in LDA Space', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Decision boundary plot saved to {save_path}")
    
    plt.show()


def main():
    # Paths
    data_dir = os.path.expanduser('~/ros2_ws/src/terrain_classifier/data')
    features_path = os.path.join(data_dir, 'features_lda.npy')
    labels_path = os.path.join(data_dir, 'labels.npy')
    model_path = os.path.join(data_dir, 'terrain_classifier_model.pkl')
    
    print("=" * 60)
    print("Terrain Classification - SVM Training")
    print("=" * 60)
    
    # Load features and labels
    print("\nLoading LDA-transformed features...")
    X = np.load(features_path)
    y = np.load(labels_path)
    print(f"✓ Loaded {X.shape[0]} samples with {X.shape[1]} features")
    print(f"  Classes: {np.unique(y)}")
    
    # Split into train and test sets (80/20 split)
    print("\nSplitting data into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y  # Ensure balanced split
    )
    print(f"✓ Training samples: {len(X_train)}")
    print(f"✓ Test samples: {len(X_test)}")
    
    # Initialize classifier
    classifier = TerrainClassifier()
    
    # Train with grid search
    classifier.train(X_train, y_train, use_grid_search=True)
    
    # Evaluate on test set
    accuracy, cm, y_pred = classifier.evaluate(X_test, y_test)
    
    # Perform cross-validation on full dataset
    classifier.cross_validate(X, y, cv=5)
    
    # Save model
    classifier.save_model(model_path)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Confusion matrix
    cm_path = os.path.join(data_dir, 'confusion_matrix.png')
    plot_confusion_matrix(cm, classifier.label_encoder.classes_, save_path=cm_path)
    
    # Decision boundary
    db_path = os.path.join(data_dir, 'decision_boundary.png')
    plot_decision_boundary_2d(X, y, classifier, save_path=db_path)
    
    # Print final summary
    print("\n" + "=" * 60)
    print("Training Complete - Summary")
    print("=" * 60)
    print(f"Final Test Accuracy: {accuracy*100:.2f}%")
    print(f"Model saved to: {model_path}")
    print(f"\nThe model is ready to use for real-time terrain classification!")
    print("=" * 60)
    
    print("\n" + "Next steps:")
    print("1. Build ROS2 classifier node that uses this trained model")
    print("2. Test with Arduino IMU when it arrives (Jan 8)")
    print("3. Record demo video of live classification")

if __name__ == '__main__':
    main()
