from dataset import *
from dataloader import *
from trainer import *
from config import *
from utils import *
from model import TinyBERT4NILM  # Only import TinyBERT

import argparse
import torch
import os
import numpy as np
import random


def train_tinybert(args, export_root=None, resume=True):
    """Train TinyBERT4NILM directly without any teacher"""
    print("\n" + "="*60)
    print("Training TinyBERT4NILM (Lightweight Model)")
    print("="*60)
    
    args.validation_size = 0.1
    if args.dataset_code == 'redd_lf':
        args.house_indicies = [2, 3, 4, 5, 6]
        dataset = REDD_LF_Dataset(args)
    elif args.dataset_code == 'uk_dale':
        args.house_indicies = [1, 3, 4, 5]
        dataset = UK_DALE_Dataset(args)

    x_mean, x_std = dataset.get_mean_std()
    stats = (x_mean, x_std)

    # Create TinyBERT model
    model = TinyBERT4NILM(args)

    if export_root == None:
        folder_name = '-'.join(args.appliance_names)
        export_root = 'experiments_tinybert/' + args.dataset_code + '/' + folder_name

    # Use standard dataloader (no BERT masking for faster training)
    dataloader = NILMDataloader(args, dataset, bert=False)
    train_loader, val_loader = dataloader.get_dataloaders()

    trainer = Trainer(args, model, train_loader,
                    val_loader, stats, export_root)
    
    if args.num_epochs > 0:
        if resume:
            try:
                model.load_state_dict(torch.load(os.path.join(
                    export_root, 'best_acc_model.pth'), map_location='cpu'))
                print('Successfully loaded previous TinyBERT model, continue training...')
            except FileNotFoundError:
                print('No previous model found, training new TinyBERT model...')
        
        print(f"\nTraining for {args.num_epochs} epochs...")
        trainer.train()

    # Test on held-out data
    print("\n" + "="*60)
    print("Testing TinyBERT Model")
    print("="*60)
    
    args.validation_size = 1.
    if args.dataset_code == 'redd_lf':
        args.house_indicies = [1]
        dataset = REDD_LF_Dataset(args, stats)
    elif args.dataset_code == 'uk_dale':
        args.house_indicies = [2]
        dataset = UK_DALE_Dataset(args, stats)

    dataloader = NILMDataloader(args, dataset)
    _, test_loader = dataloader.get_dataloaders()
    
    rel_err, abs_err, acc, prec, recall, f1 = trainer.test(test_loader)
    
    print('\n📊 TinyBERT Results:')
    print(f'Mean Accuracy: {acc}')
    print(f'Mean F1-Score: {f1}')
    print(f'Mean Relative Error: {rel_err}')
    print(f'Mean Absolute Error: {abs_err}')
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f'\n💾 Model Info:')
    print(f'Total parameters: {total_params:,}')
    print(f'Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB')
    
    return model, stats


def fix_random_seed_as(random_seed):
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    np.random.seed(random_seed)
    

# Parse arguments
torch.set_default_dtype(torch.float64)
parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=12345)
parser.add_argument('--dataset_code', type=str,
                    default='redd_lf', choices=['redd_lf', 'uk_dale'])
parser.add_argument('--validation_size', type=float, default=0.1)
parser.add_argument('--batch_size', type=int, default=256)  # Larger batch for faster training
parser.add_argument('--house_indicies', type=list, default=[1, 2, 3, 4, 5])
parser.add_argument('--appliance_names', type=list,
                    default=['microwave'])  # Single appliance default
parser.add_argument('--sampling', type=str, default='6s')
parser.add_argument('--cutoff', type=dict, default=None)
parser.add_argument('--threshold', type=dict, default=None)
parser.add_argument('--min_on', type=dict, default=None)
parser.add_argument('--min_off', type=dict, default=None)
parser.add_argument('--window_size', type=int, default=480)
parser.add_argument('--window_stride', type=int, default=240)  # Larger stride for faster
parser.add_argument('--normalize', type=str, default='mean',
                    choices=['mean', 'minmax'])
parser.add_argument('--denom', type=int, default=2000)
parser.add_argument('--output_size', type=int, default=1)
parser.add_argument('--drop_out', type=float, default=0.1)
parser.add_argument('--mask_prob', type=float, default=0.25)
parser.add_argument('--device', type=str, default='cpu',
                    choices=['cpu', 'cuda'])
parser.add_argument('--optimizer', type=str,
                    default='adam', choices=['sgd', 'adam', 'adamw'])
parser.add_argument('--lr', type=float, default=5e-4)  # Higher LR for faster convergence
parser.add_argument('--weight_decay', type=float, default=1e-5)
parser.add_argument('--momentum', type=float, default=None)
parser.add_argument('--decay_step', type=int, default=100)
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--num_epochs', type=int, default=30)  # Reduced epochs for TinyBERT
parser.add_argument('--c0', type=dict, default=None)
parser.add_argument('--enable_lr_schedule', type=bool, default=False)

args = parser.parse_args()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("⚡ TinyBERT for NILM - Fast and Lightweight")
    print("="*70)
    
    fix_random_seed_as(args.seed)
    get_user_input(args)
    set_template(args)
    args.output_size = len(args.appliance_names)
    
    # Train TinyBERT
    model, stats = train_tinybert(args)
    
    print("\n" + "="*70)
    print("✅ TinyBERT Training Complete!")
    print("="*70)