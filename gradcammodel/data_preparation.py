"""
Data Preparation Helper

This script helps you organize and prepare your dataset for training
"""

import os
import shutil
from PIL import Image
import numpy as np

def create_dataset_structure(base_path="dataset", class_names=None):
    """Create proper dataset directory structure
    
    Args:
        base_path: Base directory for dataset
        class_names: List of class names (default: 10 generic classes)
    """
    
    if class_names is None:
        class_names = [
            "class_0", "class_1", "class_2", "class_3", "class_4",
            "class_5", "class_6", "class_7", "class_8", "class_9"
        ]
    
    print(f"📁 Creating dataset structure at: {base_path}")
    
    # Create base directory
    os.makedirs(base_path, exist_ok=True)
    
    # Create class directories
    for class_name in class_names:
        class_dir = os.path.join(base_path, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Create README file in each class directory
        readme_path = os.path.join(class_dir, "README.txt")
        with open(readme_path, 'w') as f:
            f.write(f"Class: {class_name}\n")
            f.write(f"Add your {class_name} images here\n")
            f.write(f"Supported formats: .jpg, .jpeg, .png, .gif, .bmp\n")
            f.write(f"Recommended: 100+ images per class\n")
    
    print(f"✅ Created {len(class_names)} class directories:")
    for class_name in class_names:
        print(f"   📂 {class_name}/")
    
    return base_path, class_names

def validate_dataset(dataset_path):
    """Validate dataset structure and images
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        Dict with validation results
    """
    
    print(f"🔍 Validating dataset: {dataset_path}")
    
    results = {
        'valid': True,
        'classes': [],
        'total_images': 0,
        'class_counts': {},
        'issues': []
    }
    
    if not os.path.exists(dataset_path):
        results['valid'] = False
        results['issues'].append(f"Dataset path does not exist: {dataset_path}")
        return results
    
    # Get class directories
    class_dirs = [d for d in os.listdir(dataset_path) 
                 if os.path.isdir(os.path.join(dataset_path, d)) and not d.startswith('.')]
    
    if len(class_dirs) < 2:
        results['valid'] = False
        results['issues'].append(f"Need at least 2 classes, found {len(class_dirs)}")
        return results
    
    results['classes'] = class_dirs
    
    # Check each class directory
    supported_formats = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}
    
    for class_name in class_dirs:
        class_path = os.path.join(dataset_path, class_name)
        
        # Count valid images
        valid_images = []
        invalid_files = []
        
        for filename in os.listdir(class_path):
            file_path = os.path.join(class_path, filename)
            
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(filename)[1].lower()
                
                if file_ext in supported_formats:
                    # Try to open image to validate
                    try:
                        with Image.open(file_path) as img:
                            img.verify()  # Verify it's a valid image
                        valid_images.append(filename)
                    except Exception as e:
                        invalid_files.append(f"{filename}: {str(e)}")
                else:
                    if not filename.startswith('.') and filename != 'README.txt':
                        invalid_files.append(f"{filename}: unsupported format")
        
        results['class_counts'][class_name] = len(valid_images)
        results['total_images'] += len(valid_images)
        
        # Check for issues
        if len(valid_images) < 10:
            results['issues'].append(f"Class '{class_name}': only {len(valid_images)} images (recommend 100+)")
        
        if invalid_files:
            results['issues'].append(f"Class '{class_name}': {len(invalid_files)} invalid files")
    
    # Overall validation
    if results['total_images'] < 50:
        results['issues'].append(f"Total images ({results['total_images']}) is very low")
    
    # Print results
    print(f"\n📊 Validation Results:")
    print(f"   Classes: {len(results['classes'])}")
    print(f"   Total images: {results['total_images']}")
    
    print(f"\n📂 Class breakdown:")
    for class_name, count in results['class_counts'].items():
        status = "✅" if count >= 10 else "⚠️"
        print(f"   {status} {class_name}: {count} images")
    
    if results['issues']:
        print(f"\n⚠️ Issues found:")
        for issue in results['issues']:
            print(f"   • {issue}")
    else:
        print(f"\n✅ Dataset validation passed!")
    
    return results

def prepare_images_for_training(source_dir, target_dir, target_size=(224, 224)):
    """Prepare and resize images for training
    
    Args:
        source_dir: Source dataset directory
        target_dir: Target directory for processed images
        target_size: Target image size (width, height)
    """
    
    print(f"🔧 Preparing images for training...")
    print(f"   Source: {source_dir}")
    print(f"   Target: {target_dir}")
    print(f"   Target size: {target_size}")
    
    # Create target directory
    os.makedirs(target_dir, exist_ok=True)
    
    # Process each class
    class_dirs = [d for d in os.listdir(source_dir) 
                 if os.path.isdir(os.path.join(source_dir, d)) and not d.startswith('.')]
    
    total_processed = 0
    
    for class_name in class_dirs:
        source_class_dir = os.path.join(source_dir, class_name)
        target_class_dir = os.path.join(target_dir, class_name)
        
        os.makedirs(target_class_dir, exist_ok=True)
        
        # Process images in this class
        processed_count = 0
        
        for filename in os.listdir(source_class_dir):
            if filename.startswith('.') or filename == 'README.txt':
                continue
                
            source_file = os.path.join(source_class_dir, filename)
            
            if os.path.isfile(source_file):
                try:
                    # Open and process image
                    with Image.open(source_file) as img:
                        # Convert to RGB if needed
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        
                        # Resize image
                        img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
                        
                        # Save processed image
                        name, ext = os.path.splitext(filename)
                        target_filename = f"{name}.jpg"  # Standardize to JPG
                        target_file = os.path.join(target_class_dir, target_filename)
                        
                        img_resized.save(target_file, 'JPEG', quality=95)
                        processed_count += 1
                        
                except Exception as e:
                    print(f"   ❌ Failed to process {filename}: {e}")
        
        print(f"   ✅ {class_name}: {processed_count} images processed")
        total_processed += processed_count
    
    print(f"\n✅ Image preparation complete!")
    print(f"   Total processed: {total_processed} images")
    print(f"   Ready for training: {target_dir}")
    
    return target_dir

def download_sample_dataset():
    """Download a sample dataset for testing (placeholder function)"""
    
    print("📥 Sample Dataset Download")
    print("=" * 30)
    print("This function would download a sample dataset.")
    print("For now, you can:")
    print("1. Use your own images")
    print("2. Download from public datasets like:")
    print("   • Kaggle datasets")
    print("   • ImageNet subsets") 
    print("   • CIFAR-10/100")
    print("   • Custom web scraping")
    
def main():
    """Main data preparation workflow"""
    
    print("🔧 DATA PREPARATION HELPER")
    print("=" * 40)
    
    print("Choose an option:")
    print("1. Create empty dataset structure")
    print("2. Validate existing dataset")
    print("3. Prepare/resize images for training")
    print("4. Show sample dataset info")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        # Create dataset structure
        base_path = input("Dataset directory name (default: 'dataset'): ").strip() or "dataset"
        
        custom_classes = input("Custom class names (comma-separated, or press Enter for default): ").strip()
        if custom_classes:
            class_names = [name.strip() for name in custom_classes.split(",")]
        else:
            class_names = None
        
        create_dataset_structure(base_path, class_names)
        
    elif choice == "2":
        # Validate dataset
        dataset_path = input("Dataset path to validate: ").strip()
        validate_dataset(dataset_path)
        
    elif choice == "3":
        # Prepare images
        source = input("Source dataset path: ").strip()
        target = input("Target dataset path (default: 'prepared_dataset'): ").strip() or "prepared_dataset"
        prepare_images_for_training(source, target)
        
    elif choice == "4":
        # Sample dataset info
        download_sample_dataset()
        
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()