# Game Style Transfer

A clean and modular implementation of CycleGAN for converting between realistic images and game-style images.

## 🚀 Features

- **🧠 CycleGAN Implementation**: ResNet-based generators with PatchGAN discriminators
- **⚡ Optimized Training**: Mixed Precision (AMP) for 6-8x faster training
- **🖥️ Web Interface**: Interactive Streamlit app for easy image conversion
- **📓 Jupyter Notebook**: Complete training pipeline with detailed explanations
- **🎯 Modular Design**: Clean, reusable components

## 📁 Project Structure

```
game-style-transfer/
├── src/                     # Core implementation
│   ├── models.py           # CycleGAN architecture
│   ├── utils.py            # Dataset and utilities
│   ├── config.py           # Configuration management
│   └── inference.py        # Image conversion tools
├── app/                     # Web application
│   └── streamlit_app.py    # Streamlit interface
├── notebooks/               # Training notebooks
│   └── cyclegan_training.ipynb
├── data/                    # Dataset storage
├── models/                  # Trained model files
└── outputs/                 # Generated results
```

## 🛠️ Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/game-style-transfer.git
cd game-style-transfer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Prepare your dataset:
   - Place real images in `data/real_images/`
   - Place game-style images in `data/style_images/`

## 🏃‍♂️ Quick Start

### Training

1. Open the training notebook:
```bash
jupyter notebook notebooks/cyclegan_training.ipynb
```

2. Run all cells to train your CycleGAN model

### Using the Web App

1. Start the Streamlit app:
```bash
streamlit run app/streamlit_app.py
```

2. Upload an image and transform it!

### Programmatic Usage

```python
from src.inference import ImageConverter

# Initialize converter
converter = ImageConverter()

# Load trained models
converter.load_models(
    model_path_AB='models/real_to_style_generator.pth',
    model_path_BA='models/style_to_real_generator.pth'
)

# Convert an image
result = converter.convert_image('input.jpg', direction='to_style', save_path='output.jpg')
```

## 🎯 Model Architecture

- **Generator**: ResNet-based with 9 residual blocks for 256×256 images
- **Discriminator**: PatchGAN focusing on 70×70 patches
- **Loss Functions**: Adversarial + Cycle Consistency + Identity losses
- **Optimization**: Adam with β₁=0.5, β₂=0.999, lr=1e-4

## 📊 Training Details

- **Batch Size**: 8 (optimized for stability)
- **Epochs**: 60 (extended for high quality)
- **Mixed Precision**: Enabled for faster training
- **Save Interval**: Every 15 epochs

## 🎨 Results

The model learns to transform between two domains:
- **Real → Game Style**: Convert realistic photos to game-like aesthetics
- **Game Style → Real**: Convert game images to realistic appearance

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{game-style-transfer,
  title={Game Style Transfer with CycleGAN},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/game-style-transfer}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [CycleGAN Paper](https://arxiv.org/abs/1703.10593) by Zhu et al.
- PyTorch team for the excellent deep learning framework
- Streamlit for the intuitive web framework