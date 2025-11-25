"""
Model Export Script for NeuralErase Pro

Exports trained model to ONNX or TorchScript format.
"""

import argparse
import yaml
import torch
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.generator import Generator


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    input_size: int = 256,
    device: torch.device = torch.device('cpu')
):
    """Export model to ONNX format."""
    model.eval()
    
    # Create dummy inputs
    dummy_image = torch.randn(1, 3, input_size, input_size).to(device)
    dummy_mask = torch.randn(1, 1, input_size, input_size).to(device)
    
    # Export
    torch.onnx.export(
        model,
        (dummy_image, dummy_mask),
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['image', 'mask'],
        output_names=['output'],
        dynamic_axes={
            'image': {0: 'batch_size', 2: 'height', 3: 'width'},
            'mask': {0: 'batch_size', 2: 'height', 3: 'width'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    
    print(f"Model exported to ONNX: {output_path}")


def export_to_torchscript(
    model: torch.nn.Module,
    output_path: str,
    input_size: int = 256,
    device: torch.device = torch.device('cpu')
):
    """Export model to TorchScript format."""
    model.eval()
    
    # Create dummy inputs
    dummy_image = torch.randn(1, 3, input_size, input_size).to(device)
    dummy_mask = torch.randn(1, 1, input_size, input_size).to(device)
    
    # Trace model
    traced_model = torch.jit.trace(model, (dummy_image, dummy_mask))
    
    # Save
    traced_model.save(output_path)
    
    print(f"Model exported to TorchScript: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Export NeuralErase Pro model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for exported model')
    parser.add_argument('--format', type=str, default='onnx',
                        choices=['onnx', 'torchscript'],
                        help='Export format')
    parser.add_argument('--model-config', type=str, default='config/model_config.yaml',
                        help='Path to model configuration file')
    parser.add_argument('--input-size', type=int, default=256,
                        help='Input image size')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use for export (cpu recommended)')
    
    args = parser.parse_args()
    
    # Load model configuration
    model_config = load_config(args.model_config)
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create generator
    print("Creating generator...")
    generator = Generator(
        in_channels=model_config['generator']['in_channels'],
        out_channels=model_config['generator']['out_channels'],
        base_channels=model_config['generator']['base_channels'],
        num_levels=model_config['generator']['num_levels'],
        use_attention=model_config['generator']['use_attention']
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator = generator.to(device)
    
    # Export
    print(f"Exporting to {args.format.upper()}...")
    if args.format == 'onnx':
        export_to_onnx(generator, args.output, args.input_size, device)
    elif args.format == 'torchscript':
        export_to_torchscript(generator, args.output, args.input_size, device)
    
    print("Export complete!")


if __name__ == '__main__':
    main()
