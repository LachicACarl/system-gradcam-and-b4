import matplotlib.pyplot as plt
import sys
import os

# Add src to path for imports  
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from gradcam.image_processing import get_processed_img
from gradcam.gradcam import make_gradcam_heatmap
from gradcam.visualization import display_gradcam
from models.model_definition import final_model

# Example usage of the GradCAM pipeline
def run_gradcam_example():
    # Image URL for processing
    image_url = 'https://t3.ftcdn.net/jpg/01/05/57/38/360_F_105573812_cvD4P5jo6tMPhZULX324qUYFbNpXlisD.jpg'
    
    # Process image from URL
    img_arr = get_processed_img(image_url)

    # Generate GradCAM heatmap
    # Note: 'conv3_block8_2_conv' is a layer in DenseNet201
    heatmap = make_gradcam_heatmap(img_arr, final_model, 'conv3_block8_2_conv')

    # Display the raw heatmap and overlay
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.title('Raw Heatmap')
    plt.axis('off')
    plt.matshow(heatmap)
    
    # Display GradCAM overlay on original image
    plt.subplot(1, 2, 2)
    plt.title('GradCAM Overlay')
    plt.axis('off')
    display_gradcam(get_processed_img(image_url), heatmap)
    
    plt.show()

if __name__ == "__main__":
    run_gradcam_example()