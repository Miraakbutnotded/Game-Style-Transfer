# Game Style Transfer Model 🎮→📸

A PyTorch implementation of CycleGAN for bidirectional style transfer between realistic images and game-style visuals. Transform real-world photos into game-like aesthetics or convert game screenshots into photorealistic images.

## 🌟 Features

- **Bidirectional Transformation**: Convert real photos ↔ game-style images
- **CycleGAN Architecture**: Unpaired image-to-image translation
- **Mixed Precision Training**: Optimized performance with PyTorch AMP
- **Interactive Web Interface**: Streamlit app for easy image conversion
- **Professional Code Structure**: Modular design with separated concerns
- **Comprehensive Training Pipeline**: Complete notebook with visualization

## 🏗️ Architecture

**Generators**:
- ResNet-based architecture with 9 residual blocks
- Encoder-Decoder structure with skip connections
- Instance normalization for style transfer stability

**Discriminators**:
- PatchGAN design focusing on 70×70 patches
- Progressive downsampling with LeakyReLU activation
- Adversarial training for realistic outputs

**Loss Functions**:
- **Adversarial Loss**: Ensures generated images fool discriminators
- **Cycle Consistency Loss**: Maintains A→B→A ≈ A preservation
- **Identity Loss**: Preserves color composition when input matches target domain

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/game-style-transfer-model.git
cd game-style-transfer-model

# Install dependencies
pip install -r requirements.txt
```

### Training

1. **Prepare your dataset**:
   ```bash
   # Place images in respective folders
   data/real_images/     # Real photos (source domain)
   data/style_images/    # Game screenshots (target domain)
   ```

2. **Start training**:
   ```python
   # Open the Jupyter notebook
   jupyter notebook notebooks/cyclegan_training.ipynb
   
   # Or use the modular approach
   from src.config import get_default_config
   from src.models import CycleGAN
   
   config = get_default_config()
   model = CycleGAN(config)
   model.train()
   ```

### Inference

**Using the Streamlit App**:
```bash
streamlit run app/streamlit_app.py
```

**Using Python Code**:
```python
from src.inference import ImageConverter

converter = ImageConverter()
converter.load_models('models/real_to_style_generator.pth', 
                     'models/style_to_real_generator.pth')

# Convert real photo to game style
result = converter.convert_image('input.jpg', direction='to_style')
result.save('output_game_style.jpg')
```

## 📁 Project Structure

```
game-style-transfer-model/
├── src/                           # Core implementation
│   ├── models.py                  # Generator & Discriminator networks
│   ├── utils.py                   # Dataset handling & utilities
│   ├── config.py                  # Configuration management
│   └── inference.py               # Image conversion tools
├── app/
│   └── streamlit_app.py          # Interactive web interface
├── notebooks/
│   └── cyclegan_training.ipynb   # Complete training notebook
├── data/
│   ├── real_images/              # Source domain images
│   └── style_images/             # Target domain images
├── models/                        # Trained model weights
├── outputs/                       # Training outputs & samples
└── requirements.txt              # Python dependencies
```

## 🎯 Training Configuration

The model uses optimized hyperparameters for high-quality results:

- **Image Resolution**: 256×256 pixels
- **Batch Size**: 8 (optimized for GPU memory)
- **Training Epochs**: 60 (extended for quality)
- **Learning Rate**: 0.0001 (conservative for stability)
- **Loss Weights**: 
  - Cycle Consistency: 10.0
  - Identity: 5.0
  - Adversarial: 1.0

## 🔬 Technical Details

**Training Optimizations**:
- Mixed Precision (AMP) for 6-8× faster training
- Gradient scaling for numerical stability
- Progressive model saving every 15 epochs
- Real-time loss monitoring with tqdm

**Data Handling**:
- Unpaired dataset support with automatic cycling
- Dynamic batch size handling for different dataset sizes
- Robust image loading with format validation
- Normalized inputs [-1, 1] for optimal training

## 📊 Results

The model achieves high-quality bidirectional style transfer:

- **Real → Game Style**: Converts photographs into stylized game-like visuals
- **Game → Real**: Transforms game screenshots into photorealistic images
- **Cycle Consistency**: Maintains structural integrity through round-trip conversions
- **Identity Preservation**: Preserves images already in target domain

## 🛠️ Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA-compatible GPU (recommended)
- 8GB+ GPU memory for training
- Dependencies listed in `requirements.txt`

## 📚 Usage Examples

**Basic Conversion**:
```python
# Convert real photo to game style
converter.convert_image('photo.jpg', 'to_style', 'game_style.jpg')

# Convert game screenshot to realistic
converter.convert_image('screenshot.jpg', 'to_real', 'realistic.jpg')
```

**Batch Processing**:
```python
from src.utils import batch_convert_images

batch_convert_images('input_folder/', 'output_folder/', 'to_style')
```

## 🎮 Applications

- **Game Development**: Create stylized promotional materials
- **Content Creation**: Transform streaming content aesthetics
- **Art & Design**: Explore different visual styles
- **Research**: Study domain adaptation techniques
- **Photography**: Apply game-like filters to photos

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original CycleGAN paper by Zhu et al.
- PyTorch team for the deep learning framework
- Game industry for inspiration and style references
- Open source community for tools and libraries

## 📞 Contact

- **Project Link**: [https://github.com/yourusername/game-style-transfer-model](https://github.com/yourusername/game-style-transfer-model)
- **Issues**: Report bugs and request features via GitHub Issues
- **Discussions**: Join the conversation in GitHub Discussions

---

*Transform reality into gaming aesthetics and back with the power of deep learning! 🚀*