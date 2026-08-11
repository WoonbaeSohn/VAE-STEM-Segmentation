"""
VAE-based Advanced Grain Segmentation Pipeline
Image Resizing -> Feature Matrix Construction -> VAE Dimension Reduction -> t-SNE Visualization -> Optimal k Search -> K-means Clustering -> Visualization
With unified colors between t-SNE and segmentation results
"""

import os
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from scipy.signal import find_peaks
import seaborn as sns
import torch
import random
import time
from tqdm import tqdm
from image_resizer import resize_images
from feature_extractor import extract_features_from_folder, normalize_features
from vae_clustering import train_vae
from visualization import visualize_clusters_2d, save_cluster_visualization

# Fix random seeds for reproducibility
def fix_seeds(seed=42):
    """Fix all random seeds for reproducibility"""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Execute seed fixing at module level
fix_seeds(42)


def find_peak_values(scores, k_range):
    """
    Find first and second peak values in Silhouette Score.
    """
    min_height = np.max(scores) * 0.8
    peaks, _ = find_peaks(scores, height=min_height, distance=2)
    
    if len(peaks) >= 2:
        peak1_idx = peaks[0]
        peak2_idx = peaks[1]
    elif len(peaks) == 1:
        peak1_idx = peaks[0]
        scores_copy = scores.copy()
        scores_copy[peak1_idx] = 0
        peak2_idx = np.argmax(scores_copy)
    else:
        peak1_idx = np.argmax(scores)
        scores_copy = scores.copy()
        scores_copy[peak1_idx] = 0
        peak2_idx = np.argmax(scores_copy)
    
    k1 = list(k_range)[peak1_idx]
    k2 = list(k_range)[peak2_idx]
    
    return k1, k2


def analyze_metric_vs_ideal(optimal_k, scores, k_range):
    """
    Analyze the difference between metric results and ideal results.
    """
    print(f"\n=== Metric vs Ideal Results Analysis ===")
    print(f"Selected k value: {optimal_k}")
    print(f"Ideal k value range: 8-10 (user opinion)")
    
    min_k = min(k_range)
    
    # Check performance in 8-10 range for each metric
    ideal_range = range(8, 11)
    ideal_indices = [k - min_k for k in ideal_range if k in k_range]
    
    if ideal_indices:
        print(f"\nMetric performance in ideal range (8-10):")
        for i, k in enumerate(ideal_range):
            if k in k_range:
                idx = k - min_k
                print(f"k={k}: Silhouette={scores['silhouette'][idx]:.3f}, "
                      f"CH={scores['calinski_harabasz'][idx]:.1f}, "
                      f"DB={scores['davies_bouldin'][idx]:.3f}")
        
        # Best performance in ideal range
        ideal_silhouette_scores = [scores['silhouette'][idx] for idx in ideal_indices]
        best_ideal_k = list(ideal_range)[np.argmax(ideal_silhouette_scores)]
        best_ideal_score = max(ideal_silhouette_scores)
        
        print(f"\nBest performance in ideal range: k={best_ideal_k} (Silhouette={best_ideal_score:.3f})")
        
        # Difference analysis
        optimal_score = scores['silhouette'][optimal_k - min_k]
        score_diff = optimal_score - best_ideal_score
        
        print(f"\nDifference analysis:")
        print(f"Metric optimal value: k={optimal_k} (Silhouette={optimal_score:.3f})")
        print(f"Ideal range best value: k={best_ideal_k} (Silhouette={best_ideal_score:.3f})")
        print(f"Score difference: {score_diff:.3f}")
        
        if abs(score_diff) < 0.01:
            print("→ Both results show almost identical performance.")
        elif score_diff > 0:
            print("→ Metrics show better performance than ideal range.")
        else:
            print("→ Ideal range shows better performance than metrics.")
            
        # Possible reasons analysis
        print(f"\nPossible reasons:")
        print(f"1. Silhouette Score considers both intra-cluster cohesion and inter-cluster separation")
        print(f"2. For grain segmentation, visually meaningful cluster count may be more important")
        print(f"3. VAE latent space characteristics may cause some clusters to be over-segmented")
        print(f"4. Balance between domain knowledge and metric-based selection is needed")
    
    else:
        print("Ideal range (8-10) is not included in the evaluation range.")


def find_optimal_k(latent_features, min_k=2, max_k=10, random_state=42):
    """
    Find optimal k value using various metrics.
    """
    print("=== Optimal k Value Search ===")
    start_time = time.time()
    
    print("Normalizing latent features...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(latent_features)
    
    k_range = range(min_k, max_k + 1)
    scores = {
        'silhouette': [],
        'calinski_harabasz': [],
        'davies_bouldin': [],
        'inertia': []
    }
    
    print(f"Evaluating clustering for each k value ({min_k}~{max_k})...")
    
    for k in tqdm(k_range, desc="k value evaluation", unit="k"):
        k_start = time.time()
        
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(features_scaled)
        
        silhouette_avg = silhouette_score(features_scaled, cluster_labels)
        calinski_harabasz = calinski_harabasz_score(features_scaled, cluster_labels)
        davies_bouldin = davies_bouldin_score(features_scaled, cluster_labels)
        inertia = kmeans.inertia_
        
        scores['silhouette'].append(silhouette_avg)
        scores['calinski_harabasz'].append(calinski_harabasz)
        scores['davies_bouldin'].append(davies_bouldin)
        scores['inertia'].append(inertia)
        
        k_time = time.time() - k_start
        print(f"k={k}: Silhouette={silhouette_avg:.3f}, CH={calinski_harabasz:.1f}, DB={davies_bouldin:.3f} (Time: {k_time:.1f}s)")
    
    silhouette_scores = np.array(scores['silhouette'])
    optimal_k1, optimal_k2 = find_peak_values(silhouette_scores, k_range)
    
    print(f"\n=== Silhouette Score Analysis Results ===")
    print(f"First peak: k={optimal_k1} (Silhouette={silhouette_scores[optimal_k1-min_k]:.3f})")
    print(f"Second peak: k={optimal_k2} (Silhouette={silhouette_scores[optimal_k2-min_k]:.3f})")
    
    if silhouette_scores[optimal_k2-min_k] >= 0.95 * silhouette_scores[optimal_k1-min_k]:
        print(f"Second peak is also worth considering.")
        primary_k = optimal_k2
        secondary_k = optimal_k1
    else:
        primary_k = optimal_k1
        secondary_k = optimal_k2
    
    total_time = time.time() - start_time
    print(f"\nPrimary k value: {primary_k} (Silhouette={silhouette_scores[primary_k-min_k]:.3f})")
    print(f"Secondary k value: {secondary_k} (Silhouette={silhouette_scores[secondary_k-min_k]:.3f})")
    print(f"Total k value search time: {total_time:.1f}s")
    
    analyze_metric_vs_ideal(primary_k, scores, k_range)
    
    return primary_k, secondary_k, scores


def plot_k_selection_scores(scores, primary_k, secondary_k, min_k, max_k, save_path=None):
    """
    Visualize scores for k value selection.
    """
    k_range = range(min_k, max_k + 1)
    
    silhouette_scores = np.array(scores['silhouette'])
    optimal_k1, optimal_k2 = find_peak_values(silhouette_scores, k_range)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Clustering Evaluation Metrics for K Value Selection', fontsize=16)
    
    # Silhouette Score
    axes[0, 0].plot(k_range, scores['silhouette'], 'bo-', linewidth=2, markersize=8)
    axes[0, 0].axvline(x=primary_k, color='red', linestyle='--', alpha=0.7, label=f'Primary k={primary_k}')
    axes[0, 0].axvline(x=secondary_k, color='purple', linestyle='--', alpha=0.7, label=f'Secondary k={secondary_k}')
    axes[0, 0].axvline(x=optimal_k1, color='green', linestyle=':', alpha=0.7, label=f'First peak k={optimal_k1}')
    axes[0, 0].axvline(x=optimal_k2, color='orange', linestyle=':', alpha=0.7, label=f'Second peak k={optimal_k2}')
    axes[0, 0].set_title('Silhouette Score (Higher is Better)')
    axes[0, 0].set_xlabel('k')
    axes[0, 0].set_ylabel('Silhouette Score')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Calinski-Harabasz Score
    axes[0, 1].plot(k_range, scores['calinski_harabasz'], 'go-', linewidth=2, markersize=8)
    axes[0, 1].axvline(x=primary_k, color='red', linestyle='--', alpha=0.7, label=f'Primary k={primary_k}')
    axes[0, 1].axvline(x=secondary_k, color='purple', linestyle='--', alpha=0.7, label=f'Secondary k={secondary_k}')
    axes[0, 1].set_title('Calinski-Harabasz Score (Higher is Better)')
    axes[0, 1].set_xlabel('k')
    axes[0, 1].set_ylabel('CH Score')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Davies-Bouldin Score
    axes[1, 0].plot(k_range, scores['davies_bouldin'], 'ro-', linewidth=2, markersize=8)
    axes[1, 0].axvline(x=primary_k, color='red', linestyle='--', alpha=0.7, label=f'Primary k={primary_k}')
    axes[1, 0].axvline(x=secondary_k, color='purple', linestyle='--', alpha=0.7, label=f'Secondary k={secondary_k}')
    axes[1, 0].set_title('Davies-Bouldin Score (Lower is Better)')
    axes[1, 0].set_xlabel('k')
    axes[1, 0].set_ylabel('DB Score')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Elbow Method (Inertia)
    axes[1, 1].plot(k_range, scores['inertia'], 'mo-', linewidth=2, markersize=8)
    axes[1, 1].axvline(x=primary_k, color='red', linestyle='--', alpha=0.7, label=f'Primary k={primary_k}')
    axes[1, 1].axvline(x=secondary_k, color='purple', linestyle='--', alpha=0.7, label=f'Secondary k={secondary_k}')
    axes[1, 1].set_title('Elbow Method (Inertia)')
    axes[1, 1].set_xlabel('k')
    axes[1, 1].set_ylabel('Inertia')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"K value selection graph saved: {save_path}")
    
    plt.show()


def get_auto_colors(n_clusters):
    """
    Automatically assign colors based on the number of clusters.
    Returns a list of color hex codes or RGB tuples.
    """
    if n_clusters <= 10:
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', 
                 '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9']
        return colors[:n_clusters]
    else:
        return plt.cm.Set3(np.linspace(0, 1, n_clusters))


def visualize_latent_space_tsne(latent_features, cluster_labels=None, colors=None, save_path=None, title_suffix=""):
    """
    Visualize latent space in 2D using t-SNE with unified colors.
    
    Parameters:
    - latent_features: VAE latent features
    - cluster_labels: cluster labels (optional)
    - colors: list of colors for each cluster (must match with segmentation result colors)
    - save_path: path to save the figure
    - title_suffix: additional text for title
    """
    print("=== t-SNE Latent Space Visualization ===")
    
    print("Applying t-SNE... (This process may take a long time)")
    start_time = time.time()
    
    n_samples = latent_features.shape[0]
    perplexity = min(30, max(5, n_samples // 4))
    print(f"Data size: {n_samples}, perplexity: {perplexity}")
    
    # More stable t-SNE with PCA initialization
    tsne = TSNE(n_components=2, 
                random_state=42, 
                perplexity=perplexity, 
                max_iter=1000, 
                init='pca',  # Use PCA for initialization (more stable)
                learning_rate='auto',  # Adaptive learning rate
                verbose=1)
    latent_2d = tsne.fit_transform(latent_features)
    
    tsne_time = time.time() - start_time
    print(f"t-SNE completed! Time: {tsne_time:.1f}s")
    
    plt.figure(figsize=(12, 8))
    
    if cluster_labels is not None:
        unique_labels = np.unique(cluster_labels)
        
        # Use provided colors or get automatic colors
        if colors is None:
            colors = get_auto_colors(len(unique_labels))
        
        # Convert hex colors to RGB if needed
        if isinstance(colors, list) and len(colors) > 0 and isinstance(colors[0], str):
            colors = [to_rgb(c) for c in colors]
        
        for i, label in enumerate(unique_labels):
            mask = cluster_labels == label
            plt.scatter(latent_2d[mask, 0], latent_2d[mask, 1], 
                       c=[colors[i]], label=f'Cluster {label}', alpha=0.7, s=50)
        
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title(f't-SNE Visualization of VAE Latent Space\n({len(unique_labels)} clusters){title_suffix}')
    else:
        plt.scatter(latent_2d[:, 0], latent_2d[:, 1], alpha=0.6, s=30)
        plt.title(f't-SNE Visualization of VAE Latent Space\n(No clustering){title_suffix}')
    
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE visualization saved: {save_path}")
    
    plt.show()
    
    return latent_2d


def vae_pipeline_advanced(input_folder, output_folder=None, target_size=(128, 128), 
                         k_clusters=None, min_k=2, max_k=10, latent_dim=32, num_epochs=50, batch_size=128,
                         learning_rate=1e-3, beta=0.1, visualize=True, save_results=True, 
                         use_gpu=True):
    """
    Execute VAE-based advanced grain segmentation pipeline with unified colors.
    
    Parameters:
    - k_clusters: If specified, use this k value directly (skip optimal k search)
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
    pipeline_start_time = time.time()
    print("=== VAE-based Advanced Grain Segmentation Pipeline ===")
    print(f"Input folder: {input_folder}")
    print(f"Resize size: {target_size}")
    
    if k_clusters is not None:
        print(f"Clustering mode: Fixed k={k_clusters} (skip metric evaluation)")
    else:
        print(f"k value range: {min_k}~{max_k} (automatic search)")
    
    print(f"VAE latent dimensions: {latent_dim}")
    print(f"Training epochs: {num_epochs}")
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Pipeline start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 1. Image resizing
    step_start = time.time()
    print("Step 1: Image resizing...")
    if output_folder is None:
        output_folder = input_folder + "_resized"
    
    resize_images(input_folder, output_folder, target_size)
    step_time = time.time() - step_start
    print(f"Resizing completed: {output_folder} (Time: {step_time:.1f}s)")
    print()
    
    # 2. Feature matrix construction
    step_start = time.time()
    print("Step 2: Feature matrix construction...")
    feature_matrix_raw = extract_features_from_folder(output_folder)
    print(f"Raw feature matrix size: {feature_matrix_raw.shape}")
    
    # Transpose: (num_images, pixels) -> (pixels, num_images)
    # Each row becomes a pixel position, each column is an image
    feature_matrix = feature_matrix_raw.T
    print(f"Transposed feature matrix size: {feature_matrix.shape}")
    print(f"  - {feature_matrix.shape[0]} pixel positions")
    print(f"  - {feature_matrix.shape[1]} images")
    
    print("Normalizing features...")
    normalized_features = normalize_features(feature_matrix)
    step_time = time.time() - step_start
    print(f"Normalized feature size: {normalized_features.shape} (Time: {step_time:.1f}s)")
    print()
    
    # 3. VAE dimension reduction (with save/load functionality)
    step_start = time.time()
    print("Step 3: VAE dimension reduction...")
    
    # Create a unique filename based on input folder and parameters
    latent_file = f"vae_advanced_latent_features_{os.path.basename(input_folder.rstrip('/'))}_size{target_size[0]}x{target_size[1]}_dim{latent_dim}_epochs{num_epochs}.npy"
    
    # Check if latent features file exists
    if os.path.exists(latent_file):
        print(f"Loading saved latent features from {latent_file}...")
        latent_features = np.load(latent_file)
        print(f"Loaded latent features shape: {latent_features.shape}")
        print("✅ Using saved latent features (VAE training skipped)")
        step_time = time.time() - step_start
        print(f"Latent features loaded! (Time: {step_time:.1f}s)")
        print()
    else:
        print(f"Latent features file not found. Training VAE...")
        print(f"VAE training started (epochs: {num_epochs}, batch size: {batch_size})")
        try:
            vae, latent_features = train_vae(
                feature_matrix, 
                latent_dim=latent_dim,
                num_epochs=num_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                beta=beta,
                device=device
            )
            step_time = time.time() - step_start
            print(f"VAE training completed! Latent feature size: {latent_features.shape} (Time: {step_time:.1f}s)")
            
            # Save latent features for future use
            print(f"Saving latent features to {latent_file}...")
            np.save(latent_file, latent_features)
            print(f"✅ Latent features saved! Next run will use this file to skip VAE training.")
            print()
        except Exception as e:
            print(f"VAE training failed: {e}")
            print("Please check if PyTorch is installed: pip install torch")
            return None, feature_matrix, None
    
    # 4. t-SNE visualization (before clustering)
    if visualize:
        print("Step 4: t-SNE latent space visualization (before clustering)...")
        latent_2d = visualize_latent_space_tsne(
            latent_features, 
            cluster_labels=None,
            save_path="vae_latent_space_before_clustering.png" if save_results else None,
            title_suffix=" (Before Clustering)"
        )
        print()
    
    # 5. k value determination
    if k_clusters is not None:
        # Use specified k value directly
        print(f"Step 5: Using specified k value: {k_clusters}")
        primary_k = k_clusters
        secondary_k = None
        scores = None
        print()
    else:
        # Optimal k value search
        print("Step 5: Optimal k value search...")
        primary_k, secondary_k, scores = find_optimal_k(latent_features, min_k=min_k, max_k=max_k)
        print()
        
        # 6. k value selection visualization
        if visualize:
            print("Step 6: k value selection visualization...")
            plot_k_selection_scores(scores, primary_k, secondary_k, min_k, max_k, 
                                   save_path="vae_k_selection_scores.png" if save_results else None)
            print()
    
    # 7. K-means clustering
    if secondary_k is not None:
        print(f"Step 7: K-means clustering with both k values...")
        
        # Get colors for both k values (UNIFIED COLORS)
        colors_primary = get_auto_colors(primary_k)
        colors_secondary = get_auto_colors(secondary_k)
        
        # Primary k clustering
        print(f"Clustering with primary k value ({primary_k})...")
        kmeans_primary = KMeans(n_clusters=primary_k, random_state=42, n_init=10)
        cluster_labels_primary = kmeans_primary.fit_predict(latent_features)
        print(f"Primary K-means completed: {primary_k} clusters")
        
        # Secondary k clustering
        print(f"Clustering with secondary k value ({secondary_k})...")
        kmeans_secondary = KMeans(n_clusters=secondary_k, random_state=42, n_init=10)
        cluster_labels_secondary = kmeans_secondary.fit_predict(latent_features)
        print(f"Secondary K-means completed: {secondary_k} clusters")
        print()
    else:
        # Single k value clustering
        print(f"Step 7: K-means clustering with k={primary_k}...")
        
        colors_primary = get_auto_colors(primary_k)
        
        print(f"Clustering with k={primary_k}...")
        kmeans_primary = KMeans(n_clusters=primary_k, random_state=42, n_init=10)
        cluster_labels_primary = kmeans_primary.fit_predict(latent_features)
        print(f"K-means completed: {primary_k} clusters")
        print()
        
        cluster_labels_secondary = None
        colors_secondary = None
    
    # 8. t-SNE visualization (after clustering) - WITH UNIFIED COLORS
    if visualize:
        print("Step 8: t-SNE latent space visualization (after clustering)...")
        
        # Primary k with unified colors
        print(f"Visualizing k={primary_k} clustering...")
        visualize_latent_space_tsne(
            latent_features, 
            cluster_labels=cluster_labels_primary,
            colors=colors_primary,  # USE SAME COLORS
            save_path="vae_latent_space_k.png" if (secondary_k is None and save_results) else ("vae_latent_space_primary_k.png" if save_results else None),
            title_suffix=f" - k={primary_k}" if secondary_k is None else f" - Primary k={primary_k}"
        )
        
        # Secondary k with unified colors (only if exists)
        if secondary_k is not None:
            print(f"Visualizing secondary k ({secondary_k}) clustering...")
            visualize_latent_space_tsne(
                latent_features, 
                cluster_labels=cluster_labels_secondary,
                colors=colors_secondary,  # USE SAME COLORS
                save_path="vae_latent_space_secondary_k.png" if save_results else None,
                title_suffix=f" - Secondary k={secondary_k}"
            )
        print()
    
    # 9. Resize results to original image size
    print("Step 9: Resizing cluster labels to original image size...")
    
    sample_image = cv2.imread(os.path.join(input_folder, os.listdir(input_folder)[0]))
    original_height, original_width = sample_image.shape[:2]
    print(f"Original image size: {original_width} x {original_height}")
    
    # Primary k
    labels_2d_primary = cluster_labels_primary.reshape(target_size[1], target_size[0])
    resized_labels_primary = cv2.resize(labels_2d_primary.astype(np.uint8), 
                                       (original_width, original_height), 
                                       interpolation=cv2.INTER_NEAREST)
    final_labels_resized_primary = resized_labels_primary.flatten()
    print(f"Resized label size: {final_labels_resized_primary.shape}")
    
    # Secondary k (only if exists)
    if secondary_k is not None:
        labels_2d_secondary = cluster_labels_secondary.reshape(target_size[1], target_size[0])
        resized_labels_secondary = cv2.resize(labels_2d_secondary.astype(np.uint8), 
                                             (original_width, original_height), 
                                             interpolation=cv2.INTER_NEAREST)
        final_labels_resized_secondary = resized_labels_secondary.flatten()
        print(f"Secondary resized label size: {final_labels_resized_secondary.shape}")
    else:
        final_labels_resized_secondary = None
    
    print()
    
    # 10. Visualization (WITH UNIFIED COLORS)
    if visualize:
        print("Step 10: Result visualization (with unified colors)...")
        
        # Primary k visualization with unified colors
        k_label = f"k={primary_k}" if secondary_k is None else f"Primary k={primary_k}"
        print(f"Visualizing {k_label} results...")
        visualize_clusters_2d(final_labels_resized_primary, 
                            target_shape=(original_height, original_width),
                            colors=colors_primary,  # USE SAME COLORS AS T-SNE
                            title=f"VAE-K-means Clustering Result - {k_label}")
        
        visualize_clusters_2d(cluster_labels_primary, 
                            target_shape=target_size[::-1],
                            colors=colors_primary,  # USE SAME COLORS AS T-SNE
                            title=f"VAE-K-means Clustering Result - {k_label} (Resized)")
        
        # Secondary k visualization with unified colors (only if exists)
        if secondary_k is not None:
            print(f"Visualizing secondary k ({secondary_k}) results...")
            visualize_clusters_2d(final_labels_resized_secondary, 
                                target_shape=(original_height, original_width),
                                colors=colors_secondary,  # USE SAME COLORS AS T-SNE
                                title=f"VAE-K-means Clustering Result - Secondary k={secondary_k}")
            
            visualize_clusters_2d(cluster_labels_secondary, 
                                target_shape=target_size[::-1],
                                colors=colors_secondary,  # USE SAME COLORS AS T-SNE
                                title=f"VAE-K-means Clustering Result - Secondary k={secondary_k} (Resized)")
    
    # 11. Result saving
    if save_results:
        print("Step 11: Result saving...")
        
        # Save labels
        if secondary_k is None:
            # Single k mode
            np.savetxt('vae_labels.txt', cluster_labels_primary, fmt='%d')
            np.savetxt('vae_labels_resized.txt', final_labels_resized_primary, fmt='%d')
        else:
            # Dual k mode
            np.savetxt('vae_labels_primary.txt', cluster_labels_primary, fmt='%d')
            np.savetxt('vae_labels_resized_primary.txt', final_labels_resized_primary, fmt='%d')
            np.savetxt('vae_labels_secondary.txt', cluster_labels_secondary, fmt='%d')
            np.savetxt('vae_labels_resized_secondary.txt', final_labels_resized_secondary, fmt='%d')
        
        # Save latent features
        np.savetxt('vae_latent_features.txt', latent_features, fmt='%.6f')
        
        # Save scores (only if available)
        if scores is not None:
            np.savetxt('vae_k_scores.txt', 
                      np.column_stack([range(min_k, max_k + 1), 
                                      scores['silhouette'], 
                                      scores['calinski_harabasz'], 
                                      scores['davies_bouldin'], 
                                      scores['inertia']]), 
                      fmt='%.6f', 
                      header='k silhouette calinski_harabasz davies_bouldin inertia')
        
        # Save visualization with unified colors
        if secondary_k is None:
            # Single k mode
            save_cluster_visualization(final_labels_resized_primary, 
                                     target_shape=(original_height, original_width),
                                     filename="vae_clusters_original_size.png",
                                     colors=colors_primary,
                                     title=f"VAE-K-means Result - k={primary_k}")
            
            save_cluster_visualization(cluster_labels_primary, 
                                     target_shape=target_size[::-1],
                                     filename="vae_clusters_resized.png",
                                     colors=colors_primary,
                                     title=f"VAE-K-means Result - k={primary_k} (Resized)")
        else:
            # Dual k mode
            save_cluster_visualization(final_labels_resized_primary, 
                                     target_shape=(original_height, original_width),
                                     filename="vae_clusters_primary_original_size.png",
                                     colors=colors_primary,
                                     title=f"VAE-K-means Result - Primary k={primary_k}")
            
            save_cluster_visualization(cluster_labels_primary, 
                                     target_shape=target_size[::-1],
                                     filename="vae_clusters_primary_resized.png",
                                     colors=colors_primary,
                                     title=f"VAE-K-means Result - Primary k={primary_k} (Resized)")
            
            save_cluster_visualization(final_labels_resized_secondary, 
                                     target_shape=(original_height, original_width),
                                     filename="vae_clusters_secondary_original_size.png",
                                     colors=colors_secondary,
                                     title=f"VAE-K-means Result - Secondary k={secondary_k}")
            
            save_cluster_visualization(cluster_labels_secondary, 
                                     target_shape=target_size[::-1],
                                     filename="vae_clusters_secondary_resized.png",
                                     colors=colors_secondary,
                                     title=f"VAE-K-means Result - Secondary k={secondary_k} (Resized)")
        
        print("Result saving completed!")
        if secondary_k is None:
            print(f"- vae_labels.txt: Cluster labels (resized)")
            print(f"- vae_labels_resized.txt: Cluster labels (original size)")
            print(f"- vae_latent_features.txt: VAE latent features")
            print(f"- vae_latent_space_before_clustering.png: t-SNE before clustering")
            print(f"- vae_latent_space_k.png: t-SNE with k={primary_k} (unified colors)")
            print(f"- vae_clusters_*.png: k={primary_k} visualization (unified colors)")
        else:
            print("- vae_labels_primary.txt: Primary k cluster labels (resized)")
            print("- vae_labels_resized_primary.txt: Primary k cluster labels (original size)")
            print("- vae_labels_secondary.txt: Secondary k cluster labels (resized)")
            print("- vae_labels_resized_secondary.txt: Secondary k cluster labels (original size)")
            print("- vae_latent_features.txt: VAE latent features")
            print("- vae_k_scores.txt: k value evaluation scores")
            print("- vae_latent_space_before_clustering.png: t-SNE visualization before clustering")
            print("- vae_latent_space_primary_k.png: t-SNE visualization with primary k (unified colors)")
            print("- vae_latent_space_secondary_k.png: t-SNE visualization with secondary k (unified colors)")
            print("- vae_clusters_primary_*.png: Primary k clustering visualization (unified colors)")
            print("- vae_clusters_secondary_*.png: Secondary k clustering visualization (unified colors)")
    
    total_time = time.time() - pipeline_start_time
    print(f"\n=== VAE Pipeline Completed ===")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"Completion time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if secondary_k is not None:
        print(f"Primary k: {primary_k}, Secondary k: {secondary_k}")
    else:
        print(f"k: {primary_k}")
    print("✅ Colors are unified between t-SNE and segmentation results!")
    
    if secondary_k is not None:
        return final_labels_resized_primary, final_labels_resized_secondary, feature_matrix, latent_features, primary_k, secondary_k
    else:
        return final_labels_resized_primary, None, feature_matrix, latent_features, primary_k, None


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='VAE-based Advanced Grain Segmentation Pipeline')
    parser.add_argument('--input_folder', type=str, required=True,
                       help='Input image folder path')
    parser.add_argument('--output_folder', type=str, default=None,
                       help='Resized image save folder (default: input_folder_resized)')
    parser.add_argument('--target_size', type=int, nargs=2, default=[128, 128],
                       help='Resize target size (width height) - e.g., --target_size 128 128')
    parser.add_argument('--k_clusters', type=int, default=None,
                       help='Specific k value for clustering (skip metric evaluation, only t-SNE visualization)')
    parser.add_argument('--min_k', type=int, default=2,
                       help='Minimum k value to search (ignored if --k_clusters is specified)')
    parser.add_argument('--max_k', type=int, default=10,
                       help='Maximum k value to search (ignored if --k_clusters is specified)')
    parser.add_argument('--latent_dim', type=int, default=32,
                       help='VAE latent dimensions')
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='VAE training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--beta', type=float, default=0.1,
                       help='KL divergence weight')
    parser.add_argument('--no_gpu', action='store_true',
                       help='Disable GPU usage (CPU only)')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable visualization')
    parser.add_argument('--no_save', action='store_true',
                       help='Disable result saving')
    
    args = parser.parse_args()
    
    vae_pipeline_advanced(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        target_size=tuple(args.target_size),
        k_clusters=args.k_clusters,
        min_k=args.min_k,
        max_k=args.max_k,
        latent_dim=args.latent_dim,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        beta=args.beta,
        visualize=not args.no_visualize,
        save_results=not args.no_save,
        use_gpu=not args.no_gpu
    )


if __name__ == "__main__":
    main()
