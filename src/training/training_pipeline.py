"""
Complete Training Pipeline for DenseNet201 GradCAM Model

This script provides everything needed to train your custom 10-class classifier
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import your model
from models.model_definition import final_model

class TrainingPipeline:
    """Complete training pipeline for your GradCAM model"""
    
    def __init__(self, data_dir, num_classes=10):
        """Initialize training pipeline
        
        Args:
            data_dir: Path to your dataset directory
            num_classes: Number of classes (default: 10)
        """
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.model = final_model
        self.history = None
        
        # Training parameters
        self.img_width, self.img_height = 224, 224
        self.batch_size = 32
        self.epochs = 50
        
        # Create directories for outputs
        self.create_output_directories()
        
    def create_output_directories(self):
        """Create directories for saving models and logs"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.output_dir = f"training_output_{timestamp}"
        self.models_dir = os.path.join(self.output_dir, "models")
        self.logs_dir = os.path.join(self.output_dir, "logs")
        self.plots_dir = os.path.join(self.output_dir, "plots")
        
        for directory in [self.output_dir, self.models_dir, self.logs_dir, self.plots_dir]:
            os.makedirs(directory, exist_ok=True)
            
        print(f"📁 Created output directory: {self.output_dir}")
        
    def setup_data_generators(self):
        """Setup data generators for training and validation"""
        
        print("🔧 Setting up data generators...")
        
        # Training data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2  # 20% for validation
        )
        
        # Validation data (no augmentation)
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        self.validation_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        # Store class names
        self.class_names = list(self.train_generator.class_indices.keys())
        
        print(f"✅ Found {len(self.class_names)} classes: {self.class_names}")
        print(f"📊 Training samples: {self.train_generator.samples}")
        print(f"📊 Validation samples: {self.validation_generator.samples}")
        
        return self.train_generator, self.validation_generator
    
    def compile_model(self):
        """Compile the model with optimizer and loss function"""
        
        print("🔧 Compiling model...")
        
        # Use Adam optimizer with learning rate scheduling
        optimizer = Adam(learning_rate=0.001)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        print("✅ Model compiled successfully!")
        
        # Print model summary
        print(f"\n📋 Model Summary:")
        self.model.summary()
        
    def setup_callbacks(self):
        """Setup training callbacks"""
        
        print("🔧 Setting up callbacks...")
        
        # Model checkpoint - save best model
        checkpoint_path = os.path.join(self.models_dir, "best_model.h5")
        checkpoint = ModelCheckpoint(
            checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            verbose=1
        )
        
        # Early stopping - prevent overfitting
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # TensorBoard logging
        tensorboard = tf.keras.callbacks.TensorBoard(
            log_dir=self.logs_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
        
        self.callbacks = [checkpoint, early_stopping, reduce_lr, tensorboard]
        
        print("✅ Callbacks setup complete!")
        return self.callbacks
    
    def train_model(self):
        """Train the model"""
        
        print("🚀 Starting model training...")
        print("=" * 50)
        
        # Calculate steps per epoch
        steps_per_epoch = self.train_generator.samples // self.batch_size
        validation_steps = self.validation_generator.samples // self.batch_size
        
        print(f"📊 Training Configuration:")
        print(f"   Epochs: {self.epochs}")
        print(f"   Batch size: {self.batch_size}")
        print(f"   Steps per epoch: {steps_per_epoch}")
        print(f"   Validation steps: {validation_steps}")
        
        # Start training
        start_time = datetime.now()
        
        self.history = self.model.fit(
            self.train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=self.epochs,
            validation_data=self.validation_generator,
            validation_steps=validation_steps,
            callbacks=self.callbacks,
            verbose=1
        )
        
        end_time = datetime.now()
        training_time = end_time - start_time
        
        print(f"\n✅ Training completed!")
        print(f"⏱️ Total training time: {training_time}")
        
        return self.history
    
    def save_final_model(self):
        """Save the final trained model"""
        
        # Save full model
        final_model_path = os.path.join(self.models_dir, "final_model.h5")
        self.model.save(final_model_path)
        
        # Save weights only
        weights_path = os.path.join(self.models_dir, "final_weights.h5")
        self.model.save_weights(weights_path)
        
        # Save class names
        class_names_path = os.path.join(self.models_dir, "class_names.txt")
        with open(class_names_path, 'w') as f:
            for class_name in self.class_names:
                f.write(f"{class_name}\n")
        
        print(f"💾 Models saved:")
        print(f"   Full model: {final_model_path}")
        print(f"   Weights: {weights_path}")
        print(f"   Class names: {class_names_path}")
    
    def plot_training_history(self):
        """Plot and save training history"""
        
        if self.history is None:
            print("❌ No training history available")
            return
        
        print("📊 Generating training plots...")
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Accuracy plot
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss plot
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy plot
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3 Acc')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3 Acc')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning rate plot (if available)
        if hasattr(self.model.optimizer, 'learning_rate'):
            try:
                lr_values = [float(self.model.optimizer.learning_rate) for _ in range(len(self.history.history['loss']))]
                axes[1, 1].plot(lr_values)
                axes[1, 1].set_title('Learning Rate')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].grid(True)
            except:
                axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.plots_dir, "training_history.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Training plots saved to: {plot_path}")
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        
        print("📊 Evaluating model...")
        
        # Evaluate on validation data
        val_loss, val_accuracy, val_top3_acc = self.model.evaluate(
            self.validation_generator, 
            verbose=1
        )
        
        print(f"\n📊 Final Evaluation Results:")
        print(f"   Validation Loss: {val_loss:.4f}")
        print(f"   Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
        print(f"   Validation Top-3 Accuracy: {val_top3_acc:.4f} ({val_top3_acc*100:.2f}%)")
        
        # Save evaluation results
        eval_path = os.path.join(self.output_dir, "evaluation_results.txt")
        with open(eval_path, 'w') as f:
            f.write(f"Model Evaluation Results\n")
            f.write(f"========================\n")
            f.write(f"Validation Loss: {val_loss:.4f}\n")
            f.write(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")
            f.write(f"Validation Top-3 Accuracy: {val_top3_acc:.4f} ({val_top3_acc*100:.2f}%)\n")
            f.write(f"Number of Classes: {self.num_classes}\n")
            f.write(f"Class Names: {', '.join(self.class_names)}\n")
        
        return val_loss, val_accuracy, val_top3_acc
    
    def run_complete_training(self, data_dir):
        """Run the complete training pipeline"""
        
        print("🚀 STARTING COMPLETE TRAINING PIPELINE")
        print("=" * 60)
        
        try:
            # 1. Setup data
            self.setup_data_generators()
            
            # 2. Compile model
            self.compile_model()
            
            # 3. Setup callbacks
            self.setup_callbacks()
            
            # 4. Train model
            self.train_model()
            
            # 5. Evaluate model
            self.evaluate_model()
            
            # 6. Save everything
            self.save_final_model()
            self.plot_training_history()
            
            print(f"\n🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"📁 All outputs saved to: {self.output_dir}")
            
            return True
            
        except Exception as e:
            print(f"❌ Training pipeline failed: {e}")
            return False

def create_sample_dataset_structure():
    """Create a sample dataset directory structure"""
    
    print("📁 Creating sample dataset structure...")
    
    dataset_path = "sample_dataset"
    
    # Create 10 sample class directories
    class_names = [
        "class_0_cats", "class_1_dogs", "class_2_birds", "class_3_cars", 
        "class_4_flowers", "class_5_food", "class_6_buildings", "class_7_people",
        "class_8_nature", "class_9_objects"
    ]
    
    os.makedirs(dataset_path, exist_ok=True)
    
    for class_name in class_names:
        class_dir = os.path.join(dataset_path, class_name)
        os.makedirs(class_dir, exist_ok=True)
    
    print(f"✅ Sample dataset structure created at: {dataset_path}")
    print(f"📋 Classes: {class_names}")
    print(f"\n📝 Next steps:")
    print(f"   1. Add your images to each class folder")
    print(f"   2. Each folder should have 100+ images")
    print(f"   3. Update the data_dir path in the training script")
    
    return dataset_path

if __name__ == "__main__":
    # Create sample dataset structure
    sample_dataset = create_sample_dataset_structure()
    
    print(f"\n" + "="*60)
    print(f"🚀 TO START TRAINING:")
    print(f"="*60)
    print(f"1. Add your images to: {sample_dataset}")
    print(f"2. Update data_dir path below")
    print(f"3. Run this script")
    
    # Example usage (uncomment when your data is ready)
    """
    # Update this path to your actual dataset directory
    data_directory = "path/to/your/dataset"
    
    # Create and run training pipeline
    pipeline = TrainingPipeline(data_directory, num_classes=10)
    success = pipeline.run_complete_training(data_directory)
    
    if success:
        print("🎉 Training completed successfully!")
        print("✅ Your model is now ready for GradCAM!")
    else:
        print("❌ Training failed. Check the error messages above.")
    """