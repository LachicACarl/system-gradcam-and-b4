"""
Main entry point for the GradCAM System

This script provides a unified interface to all system components
"""

import os
import sys
import argparse

# Add src to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

def main():
    """Main entry point with command-line interface"""
    
    parser = argparse.ArgumentParser(description='GradCAM Visualization System')
    parser.add_argument('command', choices=['train', 'demo', 'serve', 'test'], 
                       help='Command to execute')
    parser.add_argument('--data', type=str, help='Path to dataset directory')
    parser.add_argument('--model', type=str, help='Path to trained model')
    parser.add_argument('--image', type=str, help='Path to image for demo')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    
    args = parser.parse_args()
    
    print("🚀 GradCAM Visualization System")
    print("=" * 40)
    
    if args.command == 'train':
        # Training pipeline
        if not args.data:
            print("❌ --data parameter required for training")
            return
            
        from training.training_pipeline import TrainingPipeline
        
        print(f"🔧 Starting training with dataset: {args.data}")
        pipeline = TrainingPipeline(args.data)
        success = pipeline.run_complete_training(args.data)
        
        if success:
            print("✅ Training completed successfully!")
        else:
            print("❌ Training failed!")
            
    elif args.command == 'demo':
        # GradCAM demonstration
        print("🎨 Running GradCAM demonstration...")
        
        # Import and run example
        sys.path.append(os.path.join(current_dir, 'examples'))
        from gradcam_example import run_gradcam_example
        
        try:
            run_gradcam_example()
            print("✅ Demo completed!")
        except Exception as e:
            print(f"❌ Demo failed: {e}")
            
    elif args.command == 'serve':
        # Start API server
        print(f"🌐 Starting API server on port {args.port}...")
        
        from api.server import app
        app.run(host='0.0.0.0', port=args.port, debug=True)
        
    elif args.command == 'test':
        # Run tests
        print("🧪 Running system tests...")
        
        # Run basic system test
        try:
            # Test imports
            from models.model_definition import final_model
            from gradcam.gradcam import make_gradcam_heatmap
            from gradcam.image_processing import get_processed_img
            
            print("✅ All imports successful!")
            print("✅ System is ready to use!")
            
        except Exception as e:
            print(f"❌ System test failed: {e}")

def show_status():
    """Show system status and available commands"""
    
    print("📊 GRADCAM SYSTEM STATUS")
    print("=" * 30)
    
    # Check if model exists
    try:
        from models.model_definition import final_model
        print("✅ Model: Ready (needs training)")
    except:
        print("❌ Model: Import failed")
    
    # Check if GradCAM components exist
    try:
        from gradcam import make_gradcam_heatmap, get_processed_img, display_gradcam
        print("✅ GradCAM: Ready")
    except:
        print("❌ GradCAM: Import failed")
    
    # Check if API components exist
    try:
        from api.server import app
        print("✅ API Server: Ready")
    except:
        print("❌ API Server: Import failed")
        
    print(f"\n📋 AVAILABLE COMMANDS:")
    print(f"   python main.py train --data <dataset_path>")
    print(f"   python main.py demo")
    print(f"   python main.py serve --port 5000")  
    print(f"   python main.py test")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments, show status
        show_status()
    else:
        # Run with arguments
        main()