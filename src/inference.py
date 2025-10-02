"""
Image conversion and inference utilities

This module contains functions for converting images using trained CycleGAN models.
"""

import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt

from .models import Generator
from .utils import get_transforms, tensor_to_pil


class ImageConverter:
    """
    Class for converting images using trained CycleGAN models
    """
    
    def __init__(self, device='auto'):
        """
        Initialize the converter
        
        Args:
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.G_AB = None  # Real → Style generator
        self.G_BA = None  # Style → Real generator
        self.transform = get_transforms()
    
    def load_models(self, model_path_AB=None, model_path_BA=None):
        """
        Load trained generator models
        
        Args:
            model_path_AB: Path to Real→Style generator
            model_path_BA: Path to Style→Real generator
        """
        if model_path_AB:
            self.G_AB = Generator().to(self.device)
            self.G_AB.load_state_dict(torch.load(model_path_AB, map_location=self.device))
            self.G_AB.eval()
            print(f"Loaded Real→Style generator from {model_path_AB}")
        
        if model_path_BA:
            self.G_BA = Generator().to(self.device)
            self.G_BA.load_state_dict(torch.load(model_path_BA, map_location=self.device))
            self.G_BA.eval()
            print(f"Loaded Style→Real generator from {model_path_BA}")
    
    def convert_image(self, image_path, direction='to_style', save_path=None):
        """
        Convert a single image using the loaded model
        
        Args:
            image_path: Path to input image
            direction: 'to_style' or 'to_real'
            save_path: Optional path to save result
        
        Returns:
            PIL.Image: Converted image
        """
        # Choose appropriate generator
        if direction == 'to_style':
            if self.G_AB is None:
                raise ValueError("Real→Style generator not loaded. Use load_models() first.")
            generator = self.G_AB
        else:
            if self.G_BA is None:
                raise ValueError("Style→Real generator not loaded. Use load_models() first.")
            generator = self.G_BA
        
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Generate converted image
        with torch.no_grad():
            output = generator(img_tensor)
        
        # Convert back to PIL
        result_pil = tensor_to_pil(output.squeeze(0))
        
        # Save if requested
        if save_path:
            result_pil.save(save_path)
            print(f"Converted image saved to: {save_path}")
        
        return result_pil
    
    def convert_with_preview(self, image_path, direction='to_style', save_path=None):
        """
        Convert image and show side-by-side comparison
        
        Args:
            image_path: Path to input image
            direction: 'to_style' or 'to_real'
            save_path: Optional path to save result
        
        Returns:
            PIL.Image: Converted image
        """
        # Load original image
        original_img = Image.open(image_path).convert('RGB')
        
        # Convert image
        converted_img = self.convert_image(image_path, direction, save_path)
        
        # Create side-by-side visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        ax1.imshow(original_img)
        ax1.set_title('Original Image', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        ax2.imshow(converted_img)
        ax2.set_title(f'Converted ({direction})', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return converted_img


# Convenience functions
def convert_image(image_path, model_path, direction='to_style', save_path=None, device='auto'):
    """
    Quick function to convert a single image
    
    Args:
        image_path: Path to input image
        model_path: Path to trained generator model
        direction: 'to_style' or 'to_real'
        save_path: Optional path to save result
        device: Device to use
    
    Returns:
        PIL.Image: Converted image
    """
    converter = ImageConverter(device)
    
    if direction == 'to_style':
        converter.load_models(model_path_AB=model_path)
    else:
        converter.load_models(model_path_BA=model_path)
    
    return converter.convert_image(image_path, direction, save_path)