"""
CycleGAN Model Architecture for Game Style Transfer

This module contains the Generator and Discriminator classes
extracted from the main training notebook.
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Residual block with reflection padding and instance normalization
    Helps with training stability and preserves image details
    """
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),           # Padding to avoid border artifacts
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),   # Better for style transfer than BatchNorm
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features)
        )
    
    def forward(self, x):
        return x + self.block(x)  # Skip connection


class Generator(nn.Module):
    """
    ResNet-based Generator: Encoder → Residual Blocks → Decoder
    - Encoder: Downsamples input image
    - Residual blocks: Transform features while preserving information
    - Decoder: Upsamples back to original resolution
    """
    def __init__(self, input_nc=3, output_nc=3, n_residual_blocks=9):
        super(Generator, self).__init__()
        
        # Initial convolution block (7x7 conv)
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling layers (2x downsample)
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2
        
        # Residual blocks (maintain spatial resolution, transform features)
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]
        
        # Upsampling layers (2x upsample)
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2
        
        # Output layer (7x7 conv + Tanh activation)
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, 7),
            nn.Tanh()  # Output range [-1, 1]
        ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator - outputs a matrix instead of single value
    Each element corresponds to a 70x70 patch of the input image
    This approach focuses on high-frequency details
    """
    def __init__(self, input_nc=3):
        super(Discriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            """Helper function to create discriminator blocks"""
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        # Network architecture: progressively downsample and increase channels
        self.model = nn.Sequential(
            *discriminator_block(input_nc, 64, normalize=False),  # No norm on first layer
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1)  # Final classification layer
        )
    
    def forward(self, img):
        return self.model(img)


class CycleGAN(nn.Module):
    """
    Complete CycleGAN model with both generators and discriminators
    """
    def __init__(self, input_nc=3, output_nc=3, n_residual_blocks=9):
        super(CycleGAN, self).__init__()
        
        # Generators
        self.G_AB = Generator(input_nc, output_nc, n_residual_blocks)  # Real → Style
        self.G_BA = Generator(output_nc, input_nc, n_residual_blocks)  # Style → Real
        
        # Discriminators
        self.D_A = Discriminator(input_nc)   # Discriminator for Real images
        self.D_B = Discriminator(output_nc)  # Discriminator for Style images
    
    def forward(self, real_A, real_B):
        """Forward pass for training"""
        fake_B = self.G_AB(real_A)  # Real → Style
        fake_A = self.G_BA(real_B)  # Style → Real
        
        # Cycle reconstructions
        recovered_A = self.G_BA(fake_B)  # Real → Style → Real
        recovered_B = self.G_AB(fake_A)  # Style → Real → Style
        
        return {
            'fake_A': fake_A,
            'fake_B': fake_B,
            'recovered_A': recovered_A,
            'recovered_B': recovered_B
        }