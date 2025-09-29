"""
Quick test script to verify your GradCAM setup works
Run this to test the pipeline with a pre-trained model
"""
import tensorflow as tf
from image_processing import get_processed_img

def test_setup():
    try:
        print("✅ Testing imports...")
        from gradcam import make_gradcam_heatmap
        from visualization import display_gradcam
        from model_definition import final_model
        print("✅ All imports successful!")
        
        print("\n✅ Testing image processing...")
        # Test with a simple image URL
        img_arr = get_processed_img('https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png')
        print(f"✅ Image processed successfully! Shape: {img_arr.shape}")
        
        print("\n⚠️  Model needs training before GradCAM can work properly!")
        print("   Current model has random weights - train it first!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🔧 Testing GradCAM Setup...")
    test_setup()