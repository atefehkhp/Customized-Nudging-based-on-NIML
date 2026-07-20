#!/usr/bin/env python
"""
Quick run script for TinyBERT NILM
Run this to train and test TinyBERT quickly
"""

import torch
import numpy as np
import random
import argparse
from pathlib import Path
import time

# Import your modules
from dataset import REDD_LF_Dataset, UK_DALE_Dataset
from dataloader import NILMDataloader
from model import TinyBERT4NILM
from trainer import Trainer
from utils import set_template, get_user_input
from config import *


def fix_random_seed(seed=12345):
    """Fix random seeds for reproducibility"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def quick_setup():
    """Quick setup without user input"""
    parser = argparse.ArgumentParser()
    args = parser.parse_args([])
    
    # Fixed configuration for quick testing
    args.seed = 12345
    args.dataset_code = 'redd_lf'
    args.appliance_names = ['microwave']  # Single appliance for speed
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data settings
    args.validation_size = 0.1
    args.batch_size = 256  # Larger batch for faster training
    args.window_size = 480
    args.window_stride = 240  # Larger stride for faster training
    args.sampling = '6s'
    args.normalize = 'mean'
    args.denom = 2000
    
    # Model settings
    args.output_size = len(args.appliance_names)
    args.drop_out = 0.1
    args.mask_prob = 0.25
    
    # Training settings (reduced for quick testing)
    args.num_epochs = 20  # Quick training
    args.optimizer = 'adam'
    args.lr = 5e-4  # Higher learning rate for faster convergence
    args.weight_decay = 1e-5
    args.momentum = None
    args.decay_step = 100
    args.gamma = 0.1
    args.enable_lr_schedule = False
    
    # Set NILM-specific parameters
    set_template(args)
    
    return args


def main():
    """Main function"""
    print("\n" + "="*70)
    print("⚡ TinyBERT for NILM - Quick Run")
    print("="*70)
    
    # Option to use quick setup or manual input
    print("\nSelect mode:")
    print("1. Quick run with default settings (microwave, 20 epochs)")
    print("2. Manual configuration")
    
    choice = input("Enter choice (1 or 2) [default=1]: ").strip() or "1"
    
    if choice == "1":
        args = quick_setup()
        print("\n📋 Using quick configuration:")
        print(f"  Dataset: {args.dataset_code}")
        print(f"  Appliance: {args.appliance_names[0]}")
        print(f"  Epochs: {args.num_epochs}")
        print(f"  Device: {args.device}")
    else:
        # Manual setup
        parser = argparse.ArgumentParser()
        args = parser.parse_args([])
        
        # Default values
        args.seed = 12345
        args.validation_size = 0.1
        args.batch_size = 128
        args.window_size = 480
        args.window_stride = 120
        args.sampling = '6s'
        args.normalize = 'mean'
        args.denom = 2000
        args.drop_out = 0.1
        args.mask_prob = 0.25
        args.optimizer = 'adam'
        args.lr = 1e-4
        args.weight_decay = 0.0
        args.momentum = None
        args.decay_step = 100
        args.gamma = 0.1
        args.enable_lr_schedule = False
        
        # Get user input
        get_user_input(args)
        set_template(args)
        args.output_size = len(args.appliance_names)
    
    # Fix random seed
    fix_random_seed(args.seed)
    
    # Start timer
    start_time = time.time()
    
    print("\n" + "-"*70)
    print("📊 Loading Dataset...")
    print("-"*70)
    
    # Load training dataset
    args.validation_size = 0.1
    if args.dataset_code == 'redd_lf':
        args.house_indicies = [2, 3, 4, 5, 6]
        dataset = REDD_LF_Dataset(args)
    else:
        args.house_indicies = [1, 3, 4, 5]
        dataset = UK_DALE_Dataset(args)
    
    x_mean, x_std = dataset.get_mean_std()
    stats = (x_mean, x_std)
    
    print(f"  Dataset loaded: {len(dataset.x)} samples")
    
    print("\n" + "-"*70)
    print("🏗️ Creating TinyBERT Model...")
    print("-"*70)
    
    # Create TinyBERT model
    model = TinyBERT4NILM(args)
    
    print("\n" + "-"*70)
    print("📚 Creating Dataloaders...")
    print("-"*70)
    
    # Create dataloaders
    dataloader = NILMDataloader(args, dataset, bert=False)
    train_loader, val_loader = dataloader.get_dataloaders()
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Setup export directory
    folder_name = '-'.join(args.appliance_names)
    export_root = f'experiments_tinybert/{args.dataset_code}/{folder_name}'
    
    print("\n" + "-"*70)
    print("🎯 Starting Training...")
    print("-"*70)
    
    # Create trainer and train
    trainer = Trainer(args, model, train_loader, val_loader, stats, export_root)
    trainer.train()
    
    print("\n" + "-"*70)
    print("🧪 Testing Model...")
    print("-"*70)
    
    # Test on held-out data
    args.validation_size = 1.0
    if args.dataset_code == 'redd_lf':
        args.house_indicies = [1]
        test_dataset = REDD_LF_Dataset(args, stats)
    else:
        args.house_indicies = [2]
        test_dataset = UK_DALE_Dataset(args, stats)
    
    test_dataloader = NILMDataloader(args, test_dataset)
    _, test_loader = test_dataloader.get_dataloaders()
    
    # Test
    rel_err, abs_err, acc, prec, recall, f1 = trainer.test(test_loader)
    
    # Calculate runtime
    runtime = time.time() - start_time
    
    print("\n" + "="*70)
    print("✅ TinyBERT Training Complete!")
    print("="*70)
    
    print("\n📊 Final Results:")
    print("-"*40)
    for i, app in enumerate(args.appliance_names):
        if args.output_size > 1:
            print(f"\n{app}:")
            print(f"  Accuracy: {acc[i]:.4f}")
            print(f"  F1-Score: {f1[i]:.4f}")
            print(f"  Relative Error: {rel_err[i]:.4f}")
            print(f"  Absolute Error: {abs_err[i]:.2f}")
        else:
            print(f"  Accuracy: {acc:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Relative Error: {rel_err:.4f}")
            print(f"  Absolute Error: {abs_err:.2f}")
    
    print("\n💾 Model Information:")
    print("-"*40)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")
    print(f"  Training time: {runtime/60:.1f} minutes")
    print(f"  Model saved in: {export_root}")
    
    print("\n🎉 Done!")


if __name__ == "__main__":
    # Set default tensor type
    torch.set_default_dtype(torch.float64)
    
    # Run main
    main()