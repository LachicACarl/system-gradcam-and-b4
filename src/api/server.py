"""
Flask API Server for GradCAM Visualization

This server provides REST API endpoints for the GradCAM system
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import io
import base64
import os
import sys
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from gradcam.image_processing import get_processed_img
from gradcam.gradcam import make_gradcam_heatmap
from gradcam.visualization import display_gradcam
from models.model_definition import final_model

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

@app.route('/api/gradcam', methods=['POST'])
def generate_gradcam():
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        image_file = request.files['image']
        
        # Save uploaded image temporarily
        temp_path = f"temp_{image_file.filename}"
        image_file.save(temp_path)
        
        # Process image (you'll need to modify get_processed_img to handle local files)
        img_arr = process_local_image(temp_path)
        
        # Generate GradCAM heatmap
        heatmap = make_gradcam_heatmap(img_arr, final_model, 'conv3_block8_2_conv')
        
        # Create visualization
        plt.figure(figsize=(10, 5))
        
        # Original image
        plt.subplot(1, 2, 1)
        plt.title('Original Image')
        plt.imshow(img_arr[0])
        plt.axis('off')
        
        # GradCAM overlay
        plt.subplot(1, 2, 2)
        plt.title('GradCAM Visualization')
        display_gradcam(img_arr, heatmap)
        
        # Save plot to base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=150)
        buffer.seek(0)
        
        # Convert to base64 for JSON response
        plot_data = base64.b64encode(buffer.getvalue()).decode()
        
        plt.close()
        
        # Clean up temp file
        os.remove(temp_path)
        
        return jsonify({
            'success': True,
            'gradcam_image': f"data:image/png;base64,{plot_data}",
            'predictions': get_model_predictions(img_arr)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def process_local_image(image_path):
    """Process a local image file similar to get_processed_img but for local files"""
    from PIL import Image
    import numpy as np
    
    # Open the image
    img = Image.open(image_path)
    
    # Convert to RGB if needed
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize to standard size
    new_image = img.resize((224, 224))
    
    # Transform to numpy array
    processed_image = np.asarray(new_image)
    
    # Normalize pixel values
    if processed_image.max() > 1:
        processed_image = processed_image / 255.0
    
    # Add batch dimension
    image = np.expand_dims(processed_image, axis=0)
    
    return image

def get_model_predictions(img_arr):
    """Get model predictions for the image"""
    try:
        predictions = final_model.predict(img_arr)
        
        # Get top 3 predictions
        top_indices = np.argsort(predictions[0])[-3:][::-1]
        
        # You'll need to define your class names
        class_names = [f"Class_{i}" for i in range(10)]  # Placeholder
        
        results = []
        for idx in top_indices:
            results.append({
                'class': class_names[idx],
                'confidence': float(predictions[0][idx])
            })
        
        return results
    except Exception as e:
        return [{'class': 'Error', 'confidence': 0.0}]

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'message': 'GradCAM API is running'})

if __name__ == '__main__':
    print("Starting GradCAM API server...")
    print("Make sure to train/load your model weights before using!")
    app.run(debug=True, host='0.0.0.0', port=5000)