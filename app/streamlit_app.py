#!/usr/bin/env python3
"""
🎮 Game Style Transfer App 🌫️

Transform your images between realistic and game styles using CycleGAN!
Clean and modular implementation.
"""

import os
import sys
import streamlit as st
from PIL import Image
import torch

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from inference import ImageConverter
from config import get_default_config


class StyleTransferApp:
    def __init__(self):
        self.config = get_default_config()
        self.converter = ImageConverter()
        
        # Update paths for app
        self.models_dir = "../models"
        self.outputs_dir = "../outputs"
        
        # Create directories if they don't exist
        os.makedirs(self.outputs_dir, exist_ok=True)
    
    def load_models(self):
        """Load available trained models"""
        model_files = {}
        
        if os.path.exists(self.models_dir):
            for file in os.listdir(self.models_dir):
                if file.endswith('.pth'):
                    if 'real_to_style' in file or 'G_AB' in file:
                        model_files['real_to_style'] = os.path.join(self.models_dir, file)
                    elif 'style_to_real' in file or 'G_BA' in file:
                        model_files['style_to_real'] = os.path.join(self.models_dir, file)
        
        return model_files
    
    def run_streamlit(self):
        """Run the Streamlit interface"""
        st.set_page_config(
            page_title="Game Style Transfer",
            page_icon="🎮",
            layout="wide"
        )
        
        st.title("🎮 Game Style Transfer")
        st.markdown("Transform images between realistic and game styles using CycleGAN!")
        
        # Sidebar for model selection
        st.sidebar.title("🔧 Settings")
        
        # Load available models
        available_models = self.load_models()
        
        if not available_models:
            st.error("❌ No trained models found in the models directory!")
            st.info("💡 Please train a model first using the training notebook.")
            return
        
        # Model selection
        direction = st.sidebar.selectbox(
            "🔄 Conversion Direction",
            ["Real → Game Style", "Game Style → Real"]
        )
        
        direction_key = 'real_to_style' if direction == "Real → Game Style" else 'style_to_real'
        
        if direction_key not in available_models:
            st.error(f"❌ Model for '{direction}' not found!")
            return
        
        # Load the selected model
        try:
            if direction_key == 'real_to_style':
                self.converter.load_models(model_path_AB=available_models[direction_key])
            else:
                self.converter.load_models(model_path_BA=available_models[direction_key])
            
            st.sidebar.success(f"✅ Model loaded: {direction}")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading model: {e}")
            return
        
        # Main interface
        col1, col2 = st.columns(2)
        
        with col1:
            st.header("📤 Input Image")
            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=['jpg', 'jpeg', 'png', 'webp'],
                help="Upload an image to transform"
            )
            
            if uploaded_file is not None:
                # Display original image
                original_image = Image.open(uploaded_file)
                st.image(original_image, caption="Original Image", use_column_width=True)
                
                # Transform button
                if st.button("🎨 Transform Image", type="primary"):
                    with st.spinner("🔄 Transforming image..."):
                        try:
                            # Save uploaded file temporarily
                            temp_path = f"temp_{uploaded_file.name}"
                            original_image.save(temp_path)
                            
                            # Convert image
                            direction_param = 'to_style' if direction_key == 'real_to_style' else 'to_real'
                            converted_image = self.converter.convert_image(
                                temp_path, 
                                direction=direction_param
                            )
                            
                            # Clean up temp file
                            os.remove(temp_path)
                            
                            # Store result in session state
                            st.session_state.converted_image = converted_image
                            st.session_state.original_image = original_image
                            
                        except Exception as e:
                            st.error(f"❌ Error during transformation: {e}")
        
        with col2:
            st.header("📥 Transformed Image")
            
            if 'converted_image' in st.session_state:
                st.image(
                    st.session_state.converted_image, 
                    caption=f"Transformed ({direction})", 
                    use_column_width=True
                )
                
                # Download button
                img_bytes = self.image_to_bytes(st.session_state.converted_image)
                st.download_button(
                    label="💾 Download Result",
                    data=img_bytes,
                    file_name=f"transformed_{direction_key}.png",
                    mime="image/png"
                )
            else:
                st.info("🎯 Upload an image and click 'Transform' to see results here!")
        
        # Footer
        st.markdown("---")
        st.markdown("Made with ❤️ using CycleGAN and Streamlit")
    
    def image_to_bytes(self, image):
        """Convert PIL Image to bytes for download"""
        import io
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        return img_bytes.getvalue()


def main():
    """Main entry point"""
    app = StyleTransferApp()
    app.run_streamlit()


if __name__ == "__main__":
    main()