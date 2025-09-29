"""
Quick Start Training Script

Use this for immediate training with your dataset
"""

import os
from training_pipeline import TrainingPipeline

def quick_start_training():
    """Quick start function for training"""
    
    print("🚀 QUICK START TRAINING")
    print("=" * 40)
    
    # Check if dataset exists
    possible_paths = [
        "dataset",
        "data", 
        "training_data",
        "sample_dataset",
        "../dataset",
        "../data"
    ]
    
    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path) and os.path.isdir(path):
            # Check if it has subdirectories (classes)
            subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
            if len(subdirs) >= 2:  # At least 2 classes
                dataset_path = path
                print(f"✅ Found dataset at: {path}")
                print(f"📁 Classes found: {subdirs}")
                break
    
    if dataset_path is None:
        print("❌ No dataset found!")
        print("📝 Please create a dataset with this structure:")
        print("   dataset/")
        print("   ├── class_1/")
        print("   │   ├── image1.jpg")
        print("   │   └── image2.jpg")
        print("   ├── class_2/")
        print("   │   ├── image1.jpg")
        print("   │   └── image2.jpg")
        print("   └── ...")
        
        # Create sample structure
        from training_pipeline import create_sample_dataset_structure
        create_sample_dataset_structure()
        return False
    
    # Count classes
    class_dirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    num_classes = len(class_dirs)
    
    print(f"📊 Dataset Information:")
    print(f"   Path: {dataset_path}")
    print(f"   Classes: {num_classes}")
    print(f"   Class names: {class_dirs}")
    
    # Count images in each class
    total_images = 0
    for class_name in class_dirs:
        class_path = os.path.join(dataset_path, class_name)
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
        print(f"   {class_name}: {len(images)} images")
        total_images += len(images)
    
    print(f"📊 Total images: {total_images}")
    
    if total_images < 100:
        print("⚠️ Warning: Less than 100 images found!")
        print("   Recommended: 100+ images per class for good results")
    
    # Ask for confirmation
    response = input(f"\n🚀 Start training with this dataset? (y/n): ").lower().strip()
    
    if response != 'y':
        print("❌ Training cancelled")
        return False
    
    # Start training
    print(f"\n🚀 Starting training...")
    
    try:
        # Create training pipeline
        pipeline = TrainingPipeline(dataset_path, num_classes=num_classes)
        
        # Run complete training
        success = pipeline.run_complete_training(dataset_path)
        
        if success:
            print(f"\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
            print(f"✅ Your model is ready for GradCAM!")
            print(f"📁 Check the training_output_* folder for:")
            print(f"   • Trained model files")
            print(f"   • Training plots")
            print(f"   • Evaluation results")
            
            return True
        else:
            print(f"\n❌ Training failed!")
            return False
            
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False

if __name__ == "__main__":
    success = quick_start_training()
    
    if success:
        print(f"\n🔥 NEXT STEPS:")
        print(f"1. Test your trained model with GradCAM")
        print(f"2. Run: python example_usage.py")
        print(f"3. Start the web API: python api_server.py")
    else:
        print(f"\n📝 TO GET STARTED:")
        print(f"1. Add your images to the dataset folders")
        print(f"2. Run this script again")
        print(f"3. Training will start automatically")