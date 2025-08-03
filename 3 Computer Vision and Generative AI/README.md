# Computer Vision and Generative AI - AI Photo Editing with Inpainting

This project demonstrates AI-powered photo editing using inpainting techniques. Inpainting is a computer vision technique that intelligently fills in missing or corrupted parts of images, making it useful for photo restoration, object removal, and creative editing.

## Project Overview

The project implements advanced image inpainting algorithms that can intelligently reconstruct missing parts of images based on the surrounding context. This technology is particularly useful for photo restoration, removing unwanted objects from images, and creative photo editing.

## Key Features

- **Image Inpainting**: Intelligently fills missing or corrupted image regions
- **Object Removal**: Removes unwanted objects while maintaining image coherence
- **Photo Restoration**: Repairs damaged or deteriorated photographs
- **Creative Editing**: Enables artistic modifications to images
- **Context-Aware Filling**: Uses surrounding pixels to generate realistic content

## Technical Details

### Inpainting Techniques
- **Diffusion Models**: State-of-the-art generative models for image completion
- **Attention Mechanisms**: Focus on relevant image regions for better results
- **Multi-scale Processing**: Handle different levels of detail simultaneously
- **Edge-Aware Filling**: Preserve important structural elements

### Supported Image Formats
- **Input**: JPEG, PNG, TIFF, BMP
- **Output**: High-quality reconstructed images
- **Resolution**: Supports various image sizes and aspect ratios

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for faster processing)
- Jupyter Notebook or JupyterLab

### Dependencies
```bash
pip install torch
pip install torchvision
pip install opencv-python
pip install numpy
pip install matplotlib
pip install pillow
pip install diffusers  # For diffusion-based inpainting
pip install transformers
```

## Usage

### 1. Basic Inpainting
```python
import cv2
import numpy as np
from PIL import Image

# Load image
image = cv2.imread('input_image.jpg')

# Create mask for the area to inpaint
mask = np.zeros(image.shape[:2], dtype=np.uint8)
# Define the region to inpaint (example: rectangle)
cv2.rectangle(mask, (100, 100), (200, 200), 255, -1)

# Apply inpainting
result = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
```

### 2. Advanced Inpainting with Diffusion Models
```python
from diffusers import StableDiffusionInpaintPipeline
import torch

# Load the inpainting pipeline
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16
)

# Generate inpainted image
result = pipe(
    prompt="a beautiful landscape",
    image=image,
    mask_image=mask,
    num_inference_steps=50
).images[0]
```

### 3. Interactive Mask Creation
```python
def create_mask_interactive(image_path):
    """
    Interactive tool to create masks for inpainting
    """
    # Implementation for interactive mask creation
    pass
```

## Project Structure

```
3 Computer Vision and Generative AI/
├── AI Photo Editing with Inpainting.ipynb
├── Screenshot 2025-04-22 at 7.00.42 PM.png
├── Screenshot 2025-04-22 at 7.03.00 PM.png
└── Screenshot 2025-04-22 at 7.04.32 PM.png
```

## Use Cases

### Photo Restoration
- **Damage Repair**: Fix scratches, tears, and water damage
- **Color Restoration**: Repair faded or discolored areas
- **Missing Parts**: Reconstruct lost portions of photographs

### Object Removal
- **Unwanted Objects**: Remove people, objects, or text from images
- **Background Cleanup**: Clean up cluttered backgrounds
- **Privacy Protection**: Remove sensitive information from photos

### Creative Editing
- **Artistic Modifications**: Add or modify elements in images
- **Style Transfer**: Apply artistic styles to inpainted regions
- **Composition Enhancement**: Improve image composition

## Key Learning Outcomes

1. **Computer Vision Fundamentals**: Understand image processing and manipulation
2. **Inpainting Algorithms**: Learn various techniques for image completion
3. **Deep Learning for CV**: Apply neural networks to image editing tasks
4. **Image Quality Assessment**: Evaluate inpainting results objectively

## Performance Metrics

The project evaluates inpainting quality using:
- **Structural Similarity Index (SSIM)**: Measures structural similarity
- **Peak Signal-to-Noise Ratio (PSNR)**: Measures image quality
- **Fréchet Inception Distance (FID)**: Measures generative quality
- **Human Evaluation**: Subjective quality assessment

## Advanced Features

### Multi-Modal Inpainting
- **Text-Guided**: Use text prompts to guide inpainting
- **Style-Aware**: Maintain consistent style with the original image
- **Semantic Understanding**: Understand image content for better filling

### Real-Time Processing
- **GPU Acceleration**: Leverage CUDA for faster processing
- **Batch Processing**: Handle multiple images simultaneously
- **Memory Optimization**: Efficient memory usage for large images

## Troubleshooting

- **CUDA Issues**: Ensure PyTorch is installed with CUDA support
- **Memory Errors**: Reduce image size or use gradient checkpointing
- **Quality Issues**: Adjust model parameters or try different algorithms
- **Installation Problems**: Check compatibility of dependencies

## Extensions

This project can be extended to:
- **Video Inpainting**: Apply techniques to video sequences
- **3D Inpainting**: Work with 3D models and point clouds
- **Medical Image Processing**: Apply to medical imaging applications
- **Real-Time Applications**: Develop live inpainting systems

## References

- [OpenCV Inpainting Documentation](https://docs.opencv.org/4.x/df/d3d/tutorial_py_inpainting.html)
- [Stable Diffusion Inpainting](https://huggingface.co/runwayml/stable-diffusion-inpainting)
- [Diffusion Models for Image Inpainting](https://arxiv.org/abs/2004.08968)
- [Computer Vision Resources](https://opencv.org/) 