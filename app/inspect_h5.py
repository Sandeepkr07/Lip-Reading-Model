"""
Inspect the HDF5 model file structure
"""
import h5py
import os

base_path = os.path.dirname(os.path.abspath(__file__))
unseen_path = os.path.join(base_path, '..', 'LipNet', 'evaluation', 'models', 'unseen-weights178.h5')
unseen_path = os.path.normpath(unseen_path)

print("Inspecting H5 file structure:")
print("=" * 60)

with h5py.File(unseen_path, 'r') as f:
    print("\nTop-level keys:")
    for key in f.keys():
        print(f"  - {key}")
    
    if 'model_weights' in f:
        print("\nModel weights structure:")
        model_weights = f['model_weights']
        for layer_name in model_weights.keys():
            print(f"\n  Layer: {layer_name}")
            layer_group = model_weights[layer_name]
            for weight_name in layer_group.keys():
                print(f"    - {weight_name}")
    
    if 'layer_names' in f.attrs:
        print("\nLayer names attribute:")
        print(f.attrs['layer_names'])

print("\n" + "=" * 60)
