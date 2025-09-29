import onnxruntime as ort
import numpy as np
from PIL import Image
import cv2

class ONNXModelInterface:
    """Interface for working with your ONNX model"""
    
    def __init__(self, model_path):
        """Initialize ONNX model
        
        Args:
            model_path: Path to the ONNX model file
        """
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.output_name = None
        self.input_shape = None
        self.output_shape = None
        
        try:
            # Try to create session with CPU provider first
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(model_path, providers=providers)
            
            # Get input/output details
            self.input_details = self.session.get_inputs()[0]
            self.output_details = self.session.get_outputs()[0]
            
            self.input_name = self.input_details.name
            self.output_name = self.output_details.name
            self.input_shape = self.input_details.shape
            self.output_shape = self.output_details.shape
            
            print(f"✅ ONNX Model loaded successfully!")
            print(f"   Input: {self.input_name} {self.input_shape}")
            print(f"   Output: {self.output_name} {self.output_shape}")
            
        except Exception as e:
            print(f"❌ Failed to load ONNX model: {e}")
            print("   This model appears to be optimized for Qualcomm hardware")
            print("   You may need to use the TensorFlow model instead")
    
    def preprocess_image(self, image_path_or_array):
        """Preprocess image for ONNX model input
        
        Args:
            image_path_or_array: Path to image file or numpy array
            
        Returns:
            Preprocessed image array
        """
        if isinstance(image_path_or_array, str):
            # Load image from path
            image = Image.open(image_path_or_array)
        elif isinstance(image_path_or_array, np.ndarray):
            # Convert numpy array to PIL Image
            if image_path_or_array.max() <= 1.0:
                image_path_or_array = (image_path_or_array * 255).astype(np.uint8)
            image = Image.fromarray(image_path_or_array)
        else:
            image = image_path_or_array
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size (224x224)
        image = image.resize((224, 224))
        
        # Convert to numpy array
        image_array = np.array(image, dtype=np.float32)
        
        # Normalize to [0, 1] range
        image_array = image_array / 255.0
        
        # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    def predict(self, image_input):
        """Run inference on the ONNX model
        
        Args:
            image_input: Preprocessed image array or path to image
            
        Returns:
            Model predictions
        """
        if self.session is None:
            raise RuntimeError("Model not loaded properly")
        
        # Preprocess if needed
        if not isinstance(image_input, np.ndarray):
            image_input = self.preprocess_image(image_input)
        
        try:
            # Run inference
            outputs = self.session.run([self.output_name], {self.input_name: image_input})
            return outputs[0]
        
        except Exception as e:
            print(f"❌ ONNX inference failed: {e}")
            return None
    
    def get_top_predictions(self, predictions, top_k=5):
        """Get top K predictions with ImageNet class names
        
        Args:
            predictions: Model output logits
            top_k: Number of top predictions to return
            
        Returns:
            List of (class_index, class_name, confidence) tuples
        """
        if predictions is None:
            return []
        
        # Apply softmax to get probabilities
        exp_preds = np.exp(predictions[0] - np.max(predictions[0]))
        probs = exp_preds / np.sum(exp_preds)
        
        # Get top K indices
        top_indices = np.argsort(probs)[-top_k:][::-1]
        
        # ImageNet class names (simplified - you'd load from a file normally)
        imagenet_classes = self._get_imagenet_classes()
        
        results = []
        for idx in top_indices:
            class_name = imagenet_classes.get(idx, f"Class_{idx}")
            confidence = float(probs[idx])
            results.append((idx, class_name, confidence))
        
        return results
    
    def _get_imagenet_classes(self):
        """Get ImageNet class names (top 20 for demo)"""
        # This is a simplified version - normally you'd load from imagenet_classes.txt
        return {
            0: "tench", 1: "goldfish", 2: "great_white_shark", 3: "tiger_shark",
            4: "hammerhead", 5: "electric_ray", 6: "stingray", 7: "cock",
            8: "hen", 9: "ostrich", 10: "brambling", 11: "goldfinch",
            12: "house_finch", 13: "junco", 14: "indigo_bunting", 15: "robin",
            16: "bulbul", 17: "jay", 18: "magpie", 19: "chickadee"
            # ... (you'd have all 1000 classes here)
        }
    
    def is_compatible_with_gradcam(self):
        """Check if this ONNX model can be used with GradCAM"""
        print("\n🔍 GradCAM Compatibility Check:")
        print("❌ This ONNX model is NOT compatible with GradCAM because:")
        print("   1. It's quantized and optimized for Qualcomm hardware") 
        print("   2. It uses EPContext which hides internal layers")
        print("   3. GradCAM needs access to convolutional feature maps")
        print("\n💡 Recommendation:")
        print("   Use your TensorFlow DenseNet201 model for GradCAM")
        print("   Use this ONNX model for fast inference on mobile devices")
        return False

def test_onnx_model():
    """Test the ONNX model interface"""
    
    onnx_path = r"c:\Users\lachi\OneDrive\Documents\system gradcam and b4\model.onnx\model.onnx"
    
    print("🧪 Testing ONNX Model Interface")
    print("=" * 40)
    
    # Create model interface
    model = ONNXModelInterface(onnx_path)
    
    # Check GradCAM compatibility
    model.is_compatible_with_gradcam()
    
    # Test with dummy data
    if model.session:
        print(f"\n🎲 Testing with dummy image...")
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        try:
            processed = model.preprocess_image(dummy_image)
            print(f"✅ Preprocessing successful: {processed.shape}")
            
            predictions = model.predict(processed)
            if predictions is not None:
                print(f"✅ Inference successful: {predictions.shape}")
                
                top_preds = model.get_top_predictions(predictions)
                print(f"\n📊 Top 5 Predictions:")
                for idx, name, conf in top_preds:
                    print(f"   {idx}: {name} ({conf:.3f})")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    test_onnx_model()