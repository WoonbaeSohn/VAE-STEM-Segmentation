"""
Feature Extractor Module
Extracts features from images for clustering
"""

import os
import numpy as np
import cv2


def extract_features_from_folder(folder_path):
    """
    Extract features from all images in a folder.
    Each image is flattened into a feature vector.
    
    Parameters:
    - folder_path (str): Path to the folder containing images
    
    Returns:
    - feature_matrix (numpy.ndarray): Feature matrix (num_images, feature_size)
    """
    image_files = [file for file in os.listdir(folder_path) 
                   if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if len(image_files) == 0:
        raise ValueError(f"No image files found in {folder_path}")
    
    # Read first image to determine size
    first_image = cv2.imread(os.path.join(folder_path, image_files[0]), cv2.IMREAD_GRAYSCALE)
    if first_image is None:
        raise ValueError(f"Failed to read first image: {image_files[0]}")
    
    num_images = len(image_files)
    feature_size = first_image.shape[0] * first_image.shape[1]
    
    # Initialize feature matrix
    feature_matrix = np.zeros((num_images, feature_size), dtype=np.uint8)
    
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(folder_path, image_file)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is not None:
            feature_vector = image.flatten()
            feature_matrix[i, :] = feature_vector
        else:
            print(f"Failed to read image: {image_path}")
    
    print(f"Extracted features from {num_images} images")
    print(f"Feature matrix shape: {feature_matrix.shape}")
    
    return feature_matrix


def normalize_features(feature_matrix):
    """
    Normalize feature matrix to [0, 1] range.
    
    Parameters:
    - feature_matrix (numpy.ndarray): Input feature matrix
    
    Returns:
    - normalized_matrix (numpy.ndarray): Normalized feature matrix
    """
    normalized_matrix = feature_matrix.astype(np.float32) / 255.0
    return normalized_matrix


def extract_color_features(folder_path):
    """
    Extract color features from images (RGB channels).
    
    Parameters:
    - folder_path (str): Path to the folder containing images
    
    Returns:
    - feature_matrix (numpy.ndarray): Feature matrix with color information
    """
    image_files = [file for file in os.listdir(folder_path) 
                   if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if len(image_files) == 0:
        raise ValueError(f"No image files found in {folder_path}")
    
    # Read first image to determine size
    first_image = cv2.imread(os.path.join(folder_path, image_files[0]))
    if first_image is None:
        raise ValueError(f"Failed to read first image: {image_files[0]}")
    
    num_images = len(image_files)
    feature_size = first_image.shape[0] * first_image.shape[1] * first_image.shape[2]
    
    # Initialize feature matrix
    feature_matrix = np.zeros((num_images, feature_size), dtype=np.uint8)
    
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(folder_path, image_file)
        image = cv2.imread(image_path)
        
        if image is not None:
            feature_vector = image.flatten()
            feature_matrix[i, :] = feature_vector
        else:
            print(f"Failed to read image: {image_path}")
    
    print(f"Extracted color features from {num_images} images")
    print(f"Feature matrix shape: {feature_matrix.shape}")
    
    return feature_matrix


if __name__ == "__main__":
    # Test code
    test_folder = "test_images_resized"
    
    if os.path.exists(test_folder):
        features = extract_features_from_folder(test_folder)
        normalized = normalize_features(features)
        print(f"Normalized features shape: {normalized.shape}")
        print(f"Value range: [{normalized.min():.3f}, {normalized.max():.3f}]")
    else:
        print(f"Test folder '{test_folder}' not found.")



