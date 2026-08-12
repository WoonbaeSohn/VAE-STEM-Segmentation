# VAE-STEM-Segmentation
Variational Auto Encoder for  structure segmentation of materials 
VAE-based STEM Image Segmentation PipelineThis repository contains the official Python implementation for the unsupervised grain and structural domain segmentation framework using Variational Autoencoders (VAE) and Gabor feature extraction, as presented in our manuscript.The pipeline processes high-resolution STEM/TEM micrographs through multi-scale feature extraction, VAE-based nonlinear dimension reduction, and reproducible $K$-means clustering to identify domain structures automatically.Key FeaturesMulti-Scale Feature Extraction: Generates comprehensive texture responses using Gabor filter banks.VAE Dimension Reduction: Encodes high-dimensional feature matrices into compact latent representations using standard ELBO optimization ($\text{MSE} + \beta \cdot \text{KL}$, $\beta=0.1$).Automated Metric Evaluation: Evaluates optimal K selection via Silhouette Score, Calinski-Harabasz, and Davies-Bouldin metrics.Full Reproducibility: Fixed global random seeds (42) across PyTorch, NumPy, and Scikit-Learn pipelines.

├── src/
│   ├── gabor_filter.py        # Gabor filter bank generation & magnitude response
│   ├── image_resizer.py       # Spatial preprocessing and resizing module
│   ├── feature_extractor.py   # Feature matrix construction and normalization
│   ├── vae_clustering.py      # PyTorch VAE model definition & training routine
│   └── visualization.py       # Clustering and t-SNE plot generators
├── main.py                    # Main pipeline execution script (VAE Advanced)
├── requirements.txt           # Environment dependencies
├── README.md                  # Project documentation
└── .gitignore                 # Exclusion settings for temporary artifacts
