"""
Configuration management for CycleGAN training

This module contains the default configuration and utilities
for managing training parameters.
"""

import os


def get_default_config():
    """
    Get the default configuration for CycleGAN training
    
    Returns:
        dict: Configuration dictionary
    """
    return {
        # Data paths
        'dataset_path': './data',
        'real_images_path': './data/real_images',      # Source domain (real photos)
        'style_images_path': './data/style_images',    # Target domain (game style)
        'output_dir': './outputs',
        'model_save_dir': './models',
        
        # Training hyperparameters (optimized for quality)
        'batch_size': 8,          # Larger batch for stable training
        'image_size': 256,        # Standard resolution for CycleGAN
        'learning_rate': 0.0001,  # Conservative LR for stable convergence
        'beta1': 0.5,            # Adam optimizer parameters
        'beta2': 0.999,
        'num_epochs': 60,        # Extended training for better quality
        'save_interval': 15,     # Save models every 15 epochs
        'sample_interval': 10,   # Generate samples every 10 epochs
        
        # Model architecture parameters
        'ngf': 64,               # Generator base filter count
        'ndf': 64,               # Discriminator base filter count
        'num_residual_blocks': 9, # For 256x256 image resolution
        'lambda_cycle': 10.0,    # Cycle consistency loss weight
        'lambda_identity': 5.0,  # Identity loss weight
    }


def create_directories(config):
    """
    Create necessary directories for training
    
    Args:
        config (dict): Configuration dictionary
    """
    directories = [
        config['output_dir'],
        config['model_save_dir'],
        os.path.join(config['output_dir'], 'samples'),
        os.path.join(config['output_dir'], 'logs')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def update_config(base_config, **kwargs):
    """
    Update configuration with new values
    
    Args:
        base_config (dict): Base configuration
        **kwargs: Key-value pairs to update
    
    Returns:
        dict: Updated configuration
    """
    config = base_config.copy()
    config.update(kwargs)
    return config