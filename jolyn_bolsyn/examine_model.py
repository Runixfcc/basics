import torch
import os

print("Examining model structure...")

try:
    # Check if model file exists
    model_path = 'models/best_car_condition_model.pth'
    if os.path.exists(model_path):
        print(f"Model file exists: {model_path}")
        
        # Load the model
        model = torch.load(model_path, map_location='cpu')
        
        print(f"Model type: {type(model)}")
        
        if isinstance(model, dict):
            print("Model keys:", list(model.keys()))
            
            # Check for common keys
            if 'model_state_dict' in model:
                state_dict = model['model_state_dict']
                print("State dict keys (first 10):", list(state_dict.keys())[:10])
            elif 'state_dict' in model:
                state_dict = model['state_dict']
                print("State dict keys (first 10):", list(state_dict.keys())[:10])
            else:
                print("Model dictionary structure:", {k: type(v) for k, v in model.items()})
        else:
            print("Direct model - checking attributes...")
            if hasattr(model, 'state_dict'):
                state_dict = model.state_dict()
                print("Model state dict keys (first 10):", list(state_dict.keys())[:10])
            
    else:
        print(f"Model file not found: {model_path}")
        
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()