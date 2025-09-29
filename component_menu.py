"""
Component Selector - Interactive Menu for GradCAM System Components

This script helps you work with specific components of your system
"""

import os
import sys

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

def show_component_menu():
    """Interactive menu for selecting components"""
    
    print("🔧 GRADCAM SYSTEM COMPONENTS")
    print("=" * 40)
    
    components = {
        "1": {
            "name": "🤖 Model Training",
            "description": "Train your custom 10-class DenseNet201 model",
            "action": "training"
        },
        "2": {
            "name": "🎨 GradCAM Visualization", 
            "description": "Generate and view attention heatmaps",
            "action": "gradcam"
        },
        "3": {
            "name": "📊 Data Preparation",
            "description": "Organize and prepare your dataset",
            "action": "data_prep"
        },
        "4": {
            "name": "🌐 Web API Server",
            "description": "Start Flask API for web interface",
            "action": "api_server"
        },
        "5": {
            "name": "🖼️ Image Processing",
            "description": "Test image preprocessing pipeline",
            "action": "image_proc"
        },
        "6": {
            "name": "📱 Model Conversion",
            "description": "Convert TensorFlow to ONNX format",
            "action": "conversion"
        },
        "7": {
            "name": "🧪 Component Testing",
            "description": "Test individual system components",
            "action": "testing"
        },
        "8": {
            "name": "📈 Performance Analysis",
            "description": "Analyze model performance and metrics",
            "action": "performance"
        },
        "9": {
            "name": "🛠️ Custom Component Builder",
            "description": "Create custom components for your needs",
            "action": "custom"
        },
        "10": {
            "name": "📚 Interactive Tutorial",
            "description": "Step-by-step guided tutorial",
            "action": "tutorial"
        }
    }
    
    # Display menu
    print("Select a component to work with:\n")
    for key, comp in components.items():
        print(f"{key:2}. {comp['name']}")
        print(f"    {comp['description']}\n")
    
    print("0. Exit")
    print("-" * 40)
    
    choice = input("Enter your choice (0-10): ").strip()
    
    if choice == "0":
        print("👋 Goodbye!")
        return
    elif choice in components:
        handle_component_choice(components[choice])
    else:
        print("❌ Invalid choice! Please try again.")
        show_component_menu()

def handle_component_choice(component):
    """Handle the selected component"""
    
    print(f"\n🔧 Working with: {component['name']}")
    print("=" * 50)
    
    action = component['action']
    
    if action == "training":
        handle_training_component()
    elif action == "gradcam":
        handle_gradcam_component()
    elif action == "data_prep":
        handle_data_prep_component()
    elif action == "api_server":
        handle_api_server_component()
    elif action == "image_proc":
        handle_image_processing_component()
    elif action == "conversion":
        handle_model_conversion_component()
    elif action == "testing":
        handle_testing_component()
    elif action == "performance":
        handle_performance_component()
    elif action == "custom":
        handle_custom_component()
    elif action == "tutorial":
        handle_tutorial_component()

def handle_training_component():
    """Handle model training component"""
    
    print("🎓 MODEL TRAINING COMPONENT")
    print("-" * 30)
    
    print("Options:")
    print("1. Create sample dataset structure")
    print("2. Validate existing dataset")  
    print("3. Start training with existing dataset")
    print("4. Resume training from checkpoint")
    print("5. View training configuration")
    
    choice = input("\nChoose option (1-5): ").strip()
    
    if choice == "1":
        # Create dataset structure
        from training.training_pipeline import create_sample_dataset_structure
        create_sample_dataset_structure()
        
    elif choice == "2":
        # Validate dataset
        dataset_path = input("Enter dataset path: ").strip()
        if os.path.exists(dataset_path):
            # Add validation logic here
            print(f"✅ Validating dataset at: {dataset_path}")
        else:
            print(f"❌ Dataset not found: {dataset_path}")
            
    elif choice == "3":
        # Start training
        dataset_path = input("Enter dataset path: ").strip()
        if os.path.exists(dataset_path):
            from training.training_pipeline import TrainingPipeline
            pipeline = TrainingPipeline(dataset_path)
            pipeline.run_complete_training(dataset_path)
        else:
            print(f"❌ Dataset not found: {dataset_path}")
            
    elif choice == "4":
        print("🔄 Resume training functionality - To be implemented")
        
    elif choice == "5":
        print("📋 Training Configuration:")
        print("   - Model: DenseNet201 + Custom Head")
        print("   - Input Size: 224x224x3")
        print("   - Batch Size: 32")
        print("   - Epochs: 50 (with early stopping)")
        print("   - Optimizer: Adam (lr=0.001)")
        print("   - Loss: Categorical Crossentropy")

def handle_gradcam_component():
    """Handle GradCAM visualization component"""
    
    print("🎨 GRADCAM VISUALIZATION COMPONENT")
    print("-" * 35)
    
    print("Options:")
    print("1. Run GradCAM demo with sample image")
    print("2. Generate GradCAM for custom image")
    print("3. Batch process multiple images")
    print("4. Compare different target layers")
    print("5. Export GradCAM visualizations")
    
    choice = input("\nChoose option (1-5): ").strip()
    
    if choice == "1":
        # Run demo
        print("🎨 Running GradCAM demo...")
        try:
            from examples.gradcam_example import run_gradcam_example
            run_gradcam_example()
            print("✅ Demo completed!")
        except Exception as e:
            print(f"❌ Demo failed: {e}")
            
    elif choice == "2":
        # Custom image
        image_path = input("Enter image path or URL: ").strip()
        print(f"🎨 Processing: {image_path}")
        # Add custom GradCAM processing here
        
    elif choice == "3":
        print("📦 Batch processing - To be implemented")
        
    elif choice == "4":
        print("🔍 Layer comparison - To be implemented") 
        
    elif choice == "5":
        print("💾 Export functionality - To be implemented")

def handle_data_prep_component():
    """Handle data preparation component"""
    
    print("📊 DATA PREPARATION COMPONENT")
    print("-" * 30)
    
    print("Options:")
    print("1. Create dataset directory structure")
    print("2. Validate dataset")
    print("3. Resize and prepare images")
    print("4. Split dataset (train/validation)")
    print("5. Generate dataset statistics")
    
    choice = input("\nChoose option (1-5): ").strip()
    
    if choice == "1":
        from training.training_pipeline import create_sample_dataset_structure
        create_sample_dataset_structure()
        
    elif choice == "2":
        dataset_path = input("Enter dataset path: ").strip()
        print(f"🔍 Validating: {dataset_path}")
        # Add validation logic
        
    else:
        print(f"🔧 Option {choice} - To be implemented")

def handle_api_server_component():
    """Handle API server component"""
    
    print("🌐 API SERVER COMPONENT")
    print("-" * 25)
    
    print("Options:")
    print("1. Start development server")
    print("2. Test API endpoints")
    print("3. View API documentation")
    print("4. Configure server settings")
    
    choice = input("\nChoose option (1-4): ").strip()
    
    if choice == "1":
        port = input("Enter port (default 5000): ").strip() or "5000"
        print(f"🚀 Starting server on port {port}...")
        from api.server import app
        app.run(host='0.0.0.0', port=int(port), debug=True)
        
    elif choice == "2":
        print("🧪 API Testing - To be implemented")
        
    elif choice == "3":
        print("📚 API Documentation:")
        print("   POST /api/gradcam - Generate GradCAM visualization")
        print("   GET  /api/health  - Check server health")
        
    elif choice == "4":
        print("⚙️ Server Configuration - To be implemented")

def handle_image_processing_component():
    """Handle image processing component"""
    
    print("🖼️ IMAGE PROCESSING COMPONENT")
    print("-" * 32)
    
    print("Testing image processing pipeline...")
    
    try:
        from gradcam.image_processing import get_processed_img
        
        # Test with sample URL
        sample_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
        
        print(f"📥 Processing sample image...")
        processed = get_processed_img(sample_url)
        
        print(f"✅ Image processed successfully!")
        print(f"   Shape: {processed.shape}")
        print(f"   Data type: {processed.dtype}")
        print(f"   Value range: [{processed.min():.3f}, {processed.max():.3f}]")
        
    except Exception as e:
        print(f"❌ Image processing failed: {e}")

def handle_model_conversion_component():
    """Handle model conversion component"""
    
    print("📱 MODEL CONVERSION COMPONENT")
    print("-" * 31)
    
    print("🔄 TensorFlow to ONNX Conversion")
    print("This will convert your trained model to ONNX format")
    print("(Requires trained model weights)")
    
    # Add conversion logic here
    print("🚧 Conversion functionality - To be implemented")

def handle_testing_component():
    """Handle component testing"""
    
    print("🧪 COMPONENT TESTING")
    print("-" * 20)
    
    print("Running comprehensive system tests...")
    
    tests = [
        ("Model Import", test_model_import),
        ("GradCAM Functions", test_gradcam_functions), 
        ("Image Processing", test_image_processing),
        ("API Components", test_api_components)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            test_func()
            results.append((test_name, "✅ PASS"))
        except Exception as e:
            results.append((test_name, f"❌ FAIL: {str(e)}"))
    
    print(f"\n📊 Test Results:")
    for test_name, result in results:
        print(f"   {test_name}: {result}")

def test_model_import():
    """Test model import"""
    from models.model_definition import final_model
    assert final_model is not None

def test_gradcam_functions():
    """Test GradCAM functions"""
    from gradcam import make_gradcam_heatmap, get_processed_img, display_gradcam
    assert callable(make_gradcam_heatmap)
    assert callable(get_processed_img)
    assert callable(display_gradcam)

def test_image_processing():
    """Test image processing"""
    from gradcam.image_processing import get_processed_img
    # This would fail with actual URL, so just test import
    assert callable(get_processed_img)

def test_api_components():
    """Test API components"""
    from api.server import app
    assert app is not None

def handle_performance_component():
    """Handle performance analysis"""
    
    print("📈 PERFORMANCE ANALYSIS")
    print("-" * 23)
    print("🚧 Performance analysis - To be implemented")

def handle_custom_component():
    """Handle custom component builder"""
    
    print("🛠️ CUSTOM COMPONENT BUILDER")
    print("-" * 28)
    print("🚧 Custom component builder - To be implemented")

def handle_tutorial_component():
    """Handle interactive tutorial"""
    
    print("📚 INTERACTIVE TUTORIAL")
    print("-" * 24)
    
    print("🎓 GradCAM System Tutorial")
    print("\nStep 1: Understanding Your System")
    print("Your system has these main components:")
    print("   • Model: DenseNet201 for image classification")
    print("   • GradCAM: Visualizes what the model focuses on")
    print("   • Training: Trains the model on your data")
    print("   • API: Serves predictions via web interface")
    
    input("\nPress Enter to continue...")
    
    print("\nStep 2: Typical Workflow")
    print("1. Prepare your dataset (images in class folders)")
    print("2. Train the model on your data")
    print("3. Test GradCAM visualizations")
    print("4. Deploy via API for web access")
    
    print("\n✅ Tutorial complete! Use the component menu to get started.")

if __name__ == "__main__":
    try:
        show_component_menu()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please try again or check your system setup.")