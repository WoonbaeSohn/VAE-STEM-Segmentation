"""
Visualization Module
Provides functions for visualizing clustering results
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def visualize_clusters_2d(labels, target_shape=None, colors=None, title="Cluster Assignments"):
    """
    Visualize cluster assignments as a 2D image.
    
    Parameters:
    - labels: Cluster labels (1D array)
    - target_shape: Target shape for reshaping (height, width)
    - colors: List of colors for each cluster
    - title: Plot title
    """
    # Auto-calculate target_shape if not provided
    if target_shape is None:
        num_labels = len(labels)
        sqrt_num = int(np.sqrt(num_labels))
        if sqrt_num * sqrt_num == num_labels:
            target_shape = (sqrt_num, sqrt_num)
        else:
            # Find best factorization
            for i in range(sqrt_num, 0, -1):
                if num_labels % i == 0:
                    target_shape = (i, num_labels // i)
                    break
            else:
                target_shape = (int(np.sqrt(num_labels)), int(np.sqrt(num_labels)))
    
    # Reshape labels to 2D
    labels_2d = labels.reshape(target_shape)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    if colors is not None:
        # Use custom colors
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        
        # Convert hex colors to RGB if needed
        if isinstance(colors, list) and len(colors) > 0 and isinstance(colors[0], str):
            from matplotlib.colors import to_rgb
            colors = [to_rgb(c) for c in colors]
        
        cmap = ListedColormap(colors[:n_clusters])
        plt.imshow(labels_2d, cmap=cmap, interpolation='nearest')
    else:
        # Use default colormap
        plt.imshow(labels_2d, cmap='tab10', interpolation='nearest')
    
    plt.colorbar(label='Cluster ID')
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def save_cluster_visualization(labels, target_shape=None, filename="clusters.png", 
                               colors=None, title="Cluster Assignments"):
    """
    Save cluster visualization to a file.
    
    Parameters:
    - labels: Cluster labels (1D array)
    - target_shape: Target shape for reshaping (height, width)
    - filename: Output filename
    - colors: List of colors for each cluster
    - title: Plot title
    """
    # Auto-calculate target_shape if not provided
    if target_shape is None:
        num_labels = len(labels)
        sqrt_num = int(np.sqrt(num_labels))
        if sqrt_num * sqrt_num == num_labels:
            target_shape = (sqrt_num, sqrt_num)
        else:
            for i in range(sqrt_num, 0, -1):
                if num_labels % i == 0:
                    target_shape = (i, num_labels // i)
                    break
            else:
                target_shape = (int(np.sqrt(num_labels)), int(np.sqrt(num_labels)))
    
    # Reshape labels to 2D
    labels_2d = labels.reshape(target_shape)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    if colors is not None:
        # Use custom colors
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        
        # Convert hex colors to RGB if needed
        if isinstance(colors, list) and len(colors) > 0 and isinstance(colors[0], str):
            from matplotlib.colors import to_rgb
            colors = [to_rgb(c) for c in colors]
        
        cmap = ListedColormap(colors[:n_clusters])
        plt.imshow(labels_2d, cmap=cmap, interpolation='nearest')
    else:
        # Use default colormap
        plt.imshow(labels_2d, cmap='tab10', interpolation='nearest')
    
    plt.colorbar(label='Cluster ID')
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Cluster visualization saved to {filename}")


def visualize_clusters_3d(features, labels, colors=None, title="3D Cluster Visualization"):
    """
    Visualize clusters in 3D space (uses first 3 dimensions of features).
    
    Parameters:
    - features: Feature matrix (n_samples, n_features)
    - labels: Cluster labels
    - colors: List of colors for each cluster
    - title: Plot title
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    unique_labels = np.unique(labels)
    
    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    else:
        if isinstance(colors, list) and len(colors) > 0 and isinstance(colors[0], str):
            from matplotlib.colors import to_rgb
            colors = [to_rgb(c) for c in colors]
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if features.shape[1] >= 3:
            ax.scatter(features[mask, 0], features[mask, 1], features[mask, 2],
                      c=[colors[i]], label=f'Cluster {label}', s=50, alpha=0.7)
        else:
            print("Features have less than 3 dimensions. Cannot create 3D visualization.")
            return
    
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_zlabel('Feature 3')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()


def compare_clustering_results(labels1, labels2, target_shape=None, 
                               title1="Method 1", title2="Method 2"):
    """
    Compare two clustering results side by side.
    
    Parameters:
    - labels1: First set of cluster labels
    - labels2: Second set of cluster labels
    - target_shape: Target shape for reshaping
    - title1: Title for first plot
    - title2: Title for second plot
    """
    # Auto-calculate target_shape if not provided
    if target_shape is None:
        num_labels = len(labels1)
        sqrt_num = int(np.sqrt(num_labels))
        if sqrt_num * sqrt_num == num_labels:
            target_shape = (sqrt_num, sqrt_num)
        else:
            for i in range(sqrt_num, 0, -1):
                if num_labels % i == 0:
                    target_shape = (i, num_labels // i)
                    break
            else:
                target_shape = (int(np.sqrt(num_labels)), int(np.sqrt(num_labels)))
    
    labels1_2d = labels1.reshape(target_shape)
    labels2_2d = labels2.reshape(target_shape)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot first clustering result
    im1 = axes[0].imshow(labels1_2d, cmap='tab10', interpolation='nearest')
    axes[0].set_title(title1)
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], label='Cluster ID')
    
    # Plot second clustering result
    im2 = axes[1].imshow(labels2_2d, cmap='tab10', interpolation='nearest')
    axes[1].set_title(title2)
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], label='Cluster ID')
    
    plt.tight_layout()
    plt.show()


def plot_cluster_statistics(labels):
    """
    Plot statistics about cluster distribution.
    
    Parameters:
    - labels: Cluster labels
    """
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    axes[0].bar(unique_labels, counts, color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Cluster ID')
    axes[0].set_ylabel('Number of Samples')
    axes[0].set_title('Cluster Size Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # Pie chart
    axes[1].pie(counts, labels=[f'Cluster {i}' for i in unique_labels], 
               autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Cluster Proportion')
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print("\n=== Cluster Statistics ===")
    for label, count in zip(unique_labels, counts):
        percentage = (count / len(labels)) * 100
        print(f"Cluster {label}: {count} samples ({percentage:.2f}%)")


if __name__ == "__main__":
    # Test code
    print("Visualization Module Test")
    
    # Create dummy labels (64x64 = 4096)
    dummy_labels = np.random.randint(0, 4, size=4096)
    
    print(f"Dummy labels shape: {dummy_labels.shape}")
    print(f"Number of clusters: {len(np.unique(dummy_labels))}")
    
    # Test visualization (without showing, just for testing)
    print("Testing visualization functions...")
    
    # Test cluster statistics
    plot_cluster_statistics(dummy_labels)
    
    print("Visualization test completed!")



