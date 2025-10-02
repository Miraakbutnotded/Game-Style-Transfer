"""
Dataset and utility functions for CycleGAN training

This module contains the UnpairedDataset class and other utilities
extracted from the main training notebook.
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class UnpairedDataset(Dataset):
    """
    Dataset class for CycleGAN training with unpaired images
    Handles different dataset sizes by cycling through smaller dataset
    """
    def __init__(self, root_A, root_B, transform=None):
        self.root_A = root_A  # Real images directory
        self.root_B = root_B  # Style images directory
        self.transform = transform
        
        # Get all valid image files from both directories
        self.files_A = [f for f in os.listdir(root_A) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.files_B = [f for f in os.listdir(root_B) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f'Dataset: {len(self.files_A)} real images, {len(self.files_B)} style images')
        
    def __len__(self):
        # Return size of larger dataset
        return max(len(self.files_A), len(self.files_B))
    
    def __getitem__(self, idx):
        # Use modulo to cycle through smaller dataset
        img_A_path = os.path.join(self.root_A, self.files_A[idx % len(self.files_A)])
        img_B_path = os.path.join(self.root_B, self.files_B[idx % len(self.files_B)])
        
        # Load and convert images to RGB
        img_A = Image.open(img_A_path).convert('RGB')
        img_B = Image.open(img_B_path).convert('RGB')
        
        # Apply transformations (resize, normalize, etc.)
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)
        
        return {'A': img_A, 'B': img_B}


def get_transforms(image_size=256):
    """
    Get the standard image transformations for CycleGAN training
    
    Args:
        image_size: Size to resize images to (default: 256)
    
    Returns:
        torchvision.transforms.Compose: Composed transformations
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),      # Resize to target size
        transforms.ToTensor(),                            # Convert PIL to tensor [0,1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1,1]
    ])


def denormalize_tensor(tensor):
    """
    Denormalize tensor from [-1,1] to [0,1] for display
    
    Args:
        tensor: Normalized tensor
    
    Returns:
        torch.Tensor: Denormalized tensor
    """
    return (tensor * 0.5 + 0.5).clamp(0, 1)


def tensor_to_pil(tensor):
    """
    Convert tensor to PIL Image
    
    Args:
        tensor: Image tensor (C, H, W)
    
    Returns:
        PIL.Image: PIL Image
    """
    tensor = denormalize_tensor(tensor)
    return transforms.ToPILImage()(tensor.cpu())