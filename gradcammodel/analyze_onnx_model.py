import onnx
import onnxruntime as ort
import numpy as np
import os

def analyze_onnx_model():
    """Analyze the ONNX model structure and functions"""
    
    # Paths to the ONNX files
    onnx_path = r"c:\Users\lachi\OneDrive\Documents\system gradcam and b4\model.onnx\model.onnx"
    bin_path = r"c:\Users\lachi\OneDrive\Documents\system gradcam and b4\model.onnx\model.bin"
    
    print("🔍 ONNX Model Analysis")
    print("=" * 50)
    
    try:
        # Load and analyze ONNX model
        print("📂 Loading ONNX model...")
        model = onnx.load(onnx_path)
        
        print(f"✅ Model loaded successfully!")
        print(f"📄 Model file: {os.path.basename(onnx_path)}")
        print(f"📄 Binary file: {os.path.basename(bin_path)}")
        
        # Basic model info
        print(f"\n🏗️  Model Information:")
        print(f"   IR Version: {model.ir_version}")
        print(f"   Producer: {model.producer_name}")
        print(f"   Producer Version: {model.producer_version}")
        print(f"   Model Version: {model.model_version}")
        
        # Graph information
        graph = model.graph
        print(f"\n📊 Graph Structure:")
        print(f"   Graph Name: {graph.name}")
        print(f"   Number of Nodes: {len(graph.node)}")
        print(f"   Number of Inputs: {len(graph.input)}")
        print(f"   Number of Outputs: {len(graph.output)}")
        
        # Input details
        print(f"\n🔢 Model Inputs:")
        for i, input_tensor in enumerate(graph.input):
            print(f"   Input {i+1}:")
            print(f"     Name: {input_tensor.name}")
            print(f"     Type: {input_tensor.type}")
            
            # Get input shape
            if input_tensor.type.tensor_type.shape.dim:
                shape = []
                for dim in input_tensor.type.tensor_type.shape.dim:
                    if dim.dim_value:
                        shape.append(dim.dim_value)
                    else:
                        shape.append("dynamic")
                print(f"     Shape: {shape}")
        
        # Output details  
        print(f"\n📤 Model Outputs:")
        for i, output_tensor in enumerate(graph.output):
            print(f"   Output {i+1}:")
            print(f"     Name: {output_tensor.name}")
            print(f"     Type: {output_tensor.type}")
            
            # Get output shape
            if output_tensor.type.tensor_type.shape.dim:
                shape = []
                for dim in output_tensor.type.tensor_type.shape.dim:
                    if dim.dim_value:
                        shape.append(dim.dim_value)
                    else:
                        shape.append("dynamic")
                print(f"     Shape: {shape}")
        
        # Layer/Node analysis
        print(f"\n🧠 Model Architecture (First 10 layers):")
        for i, node in enumerate(graph.node[:10]):
            print(f"   Layer {i+1}: {node.op_type}")
            if node.name:
                print(f"     Name: {node.name}")
            if node.input:
                print(f"     Inputs: {list(node.input)}")
            if node.output:
                print(f"     Outputs: {list(node.output)}")
            print()
        
        if len(graph.node) > 10:
            print(f"   ... and {len(graph.node) - 10} more layers")
        
        # Try to create ONNX Runtime session
        print(f"\n🚀 ONNX Runtime Analysis:")
        try:
            session = ort.InferenceSession(onnx_path)
            
            print(f"✅ ONNX Runtime session created successfully!")
            
            # Get input/output info from runtime
            input_details = session.get_inputs()
            output_details = session.get_outputs()
            
            print(f"\n🔢 Runtime Input Details:")
            for inp in input_details:
                print(f"   Name: {inp.name}")
                print(f"   Shape: {inp.shape}")
                print(f"   Type: {inp.type}")
            
            print(f"\n📤 Runtime Output Details:")
            for out in output_details:
                print(f"   Name: {out.name}")
                print(f"   Shape: {out.shape}")
                print(f"   Type: {out.type}")
                
        except Exception as e:
            print(f"❌ Error creating ONNX Runtime session: {e}")
        
        # Model validation
        print(f"\n✅ Model Validation:")
        try:
            onnx.checker.check_model(model)
            print("✅ Model is valid!")
        except Exception as e:
            print(f"❌ Model validation failed: {e}")
            
    except Exception as e:
        print(f"❌ Error loading ONNX model: {e}")
        print(f"   Make sure the files exist and are valid ONNX format")
        
        # Check if files exist
        print(f"\n📁 File Check:")
        print(f"   ONNX file exists: {os.path.exists(onnx_path)}")
        print(f"   Binary file exists: {os.path.exists(bin_path)}")
        
        if os.path.exists(onnx_path):
            file_size = os.path.getsize(onnx_path)
            print(f"   ONNX file size: {file_size} bytes")
        
        if os.path.exists(bin_path):
            file_size = os.path.getsize(bin_path)
            print(f"   Binary file size: {file_size} bytes ({file_size/1024/1024:.1f} MB)")

def test_onnx_inference():
    """Test ONNX model inference with dummy data"""
    
    onnx_path = r"c:\Users\lachi\OneDrive\Documents\system gradcam and b4\model.onnx\model.onnx"
    
    print(f"\n🧪 Testing ONNX Model Inference:")
    print("=" * 40)
    
    try:
        session = ort.InferenceSession(onnx_path)
        
        # Get input details
        input_details = session.get_inputs()[0]
        input_name = input_details.name
        input_shape = input_details.shape
        
        print(f"📥 Expected Input: {input_name} with shape {input_shape}")
        
        # Create dummy input data
        # Handle dynamic dimensions
        actual_shape = []
        for dim in input_shape:
            if isinstance(dim, str) or dim is None or dim < 0:
                actual_shape.append(1)  # Use 1 for batch size
            else:
                actual_shape.append(dim)
        
        dummy_input = np.random.randn(*actual_shape).astype(np.float32)
        print(f"🎲 Created dummy input with shape: {dummy_input.shape}")
        
        # Run inference
        outputs = session.run(None, {input_name: dummy_input})
        
        print(f"✅ Inference successful!")
        print(f"📤 Output shapes: {[output.shape for output in outputs]}")
        
        # Analyze outputs
        for i, output in enumerate(outputs):
            print(f"   Output {i+1}: shape {output.shape}, dtype {output.dtype}")
            if len(output.shape) == 2 and output.shape[1] <= 20:  # Likely classification
                print(f"   Looks like classification output with {output.shape[1]} classes")
                print(f"   Sample values: {output[0][:5]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Inference test failed: {e}")
        return False

if __name__ == "__main__":
    analyze_onnx_model()
    test_onnx_inference()