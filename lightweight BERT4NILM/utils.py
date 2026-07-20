import torch
import numpy as np
from sklearn.metrics import confusion_matrix
import random
import numpy as np
from transformers import BertTokenizer, BertForMaskedLM
import torch
import os  


def get_user_input(args):
    if torch.cuda.is_available():
        args.device = 'cuda:' + input('Input GPU ID: ')
    else:
        args.device = 'cpu'

    dataset_code = {'r': 'redd_lf', 'u': 'uk_dale'}
    args.dataset_code = dataset_code[input(
        'Input r for REDD, u for UK_DALE: ')]

    if args.dataset_code == 'redd_lf':
        app_dict = {
            'r': ['refrigerator'],
            'w': ['washer_dryer'],
            'm': ['microwave'],
            'd': ['dishwasher'],
        }
        args.appliance_names = app_dict[input(
            'Input r, w, m or d for target appliance: ')]

    elif args.dataset_code == 'uk_dale':
        app_dict = {
            'k': ['kettle'],
            'f': ['fridge'],
            'w': ['washing_machine'],
            'm': ['microwave'],
            'd': ['dishwasher'],
        }
        args.appliance_names = app_dict[input(
            'Input k, f, w, m or d for target appliance: ')]

    args.num_epochs = int(input('Input training epochs: '))


def set_template(args):
    args.output_size = len(args.appliance_names)
    if args.dataset_code == 'redd_lf':
        args.window_stride = 120
        args.house_indicies = [1, 2, 3, 4, 5, 6]

        args.cutoff = {
            'aggregate': 6000,
            'refrigerator': 400,
            'washer_dryer': 3500,
            'microwave': 1800,
            'dishwasher': 1200
        }

        args.threshold = {
            'refrigerator': 50,
            'washer_dryer': 20,
            'microwave': 200,
            'dishwasher': 10
        }

        args.min_on = {
            'refrigerator': 10,
            'washer_dryer': 300,
            'microwave': 2,
            'dishwasher': 300
        }

        args.min_off = {
            'refrigerator': 2,
            'washer_dryer': 26,
            'microwave': 5,
            'dishwasher': 300
        }

        args.c0 = {
            'refrigerator': 1e-6,
            'washer_dryer': 0.001,
            'microwave': 1.,
            'dishwasher': 1.
        }

    elif args.dataset_code == 'uk_dale':
        args.window_stride = 240
        args.house_indicies = [1, 2, 3, 4, 5]
        
        args.cutoff = {
            'aggregate': 6000,
            'kettle': 3100,
            'fridge': 300,
            'washing_machine': 2500,
            'microwave': 3000,
            'dishwasher': 2500
        }

        args.threshold = {
            'kettle': 2000,
            'fridge': 50,
            'washing_machine': 20,
            'microwave': 200,
            'dishwasher': 10
        }

        args.min_on = {
            'kettle': 2,
            'fridge': 10,
            'washing_machine': 300,
            'microwave': 2,
            'dishwasher': 300
        }

        args.min_off = {
            'kettle': 0,
            'fridge': 2,
            'washing_machine': 26,
            'microwave': 5,
            'dishwasher': 300
        }

        args.c0 = {
            'kettle': 1.,
            'fridge': 1e-6,
            'washing_machine': 0.01,
            'microwave': 1.,
            'dishwasher': 1.
        }

    args.optimizer = 'adam'
    args.lr = 1e-4
    args.enable_lr_schedule = False
    args.batch_size = 128


def acc_precision_recall_f1_score(pred, status):
    assert pred.shape == status.shape

    pred = pred.reshape(-1, pred.shape[-1])
    status = status.reshape(-1, status.shape[-1])
    accs, precisions, recalls, f1_scores = [], [], [], []

    for i in range(status.shape[-1]):
        tn, fp, fn, tp = confusion_matrix(status[:, i], pred[:, i], labels=[
                                          0, 1]).ravel()
        acc = (tn + tp) / (tn + fp + fn + tp)
        precision = tp / np.max((tp + fp, 1e-9))
        recall = tp / np.max((tp + fn, 1e-9))
        f1_score = 2 * (precision * recall) / \
            np.max((precision + recall, 1e-9))

        accs.append(acc)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

    return np.array(accs), np.array(precisions), np.array(recalls), np.array(f1_scores)


def relative_absolute_error(pred, label):
    assert pred.shape == label.shape

    pred = pred.reshape(-1, pred.shape[-1])
    label = label.reshape(-1, label.shape[-1])
    temp = np.full(label.shape, 1e-9)
    relative, absolute, sum_err = [], [], []

    for i in range(label.shape[-1]):
        relative_error = np.mean(np.nan_to_num(np.abs(label[:, i] - pred[:, i]) / np.max(
            (label[:, i], pred[:, i], temp[:, i]), axis=0)))
        absolute_error = np.mean(np.abs(label[:, i] - pred[:, i]))

        relative.append(relative_error)
        absolute.append(absolute_error)

    return np.array(relative), np.array(absolute)

def augment_nilm_data(dataset, factor=20, mask_prob=0.25):
    """
    Data augmentation for NILM following TinyBERT paper approach.
    Uses masking and replacement strategies.
    
    Args:
        dataset: Original NILM dataset
        factor: How many augmented samples per original sample
        mask_prob: Probability of masking/replacing values
    """
    x_original, y_original, status_original = dataset.get_data()
    
    augmented_x = []
    augmented_y = []
    augmented_status = []
    
    for _ in range(factor):
        x_aug = x_original.copy()
        
        # Apply masking/replacement
        mask = np.random.random(x_aug.shape) < mask_prob
        
        for i in range(len(x_aug)):
            if mask[i]:
                choice = np.random.random()
                if choice < 0.8:
                    # 80% - replace with noise
                    x_aug[i] = np.random.normal(0, 1)
                elif choice < 0.9:
                    # 10% - replace with random value from dataset
                    random_idx = np.random.randint(0, len(x_original))
                    x_aug[i] = x_original[random_idx]
                # 10% - keep original (no change needed)
        
        augmented_x.append(x_aug)
        augmented_y.append(y_original)
        augmented_status.append(status_original)
    
    # Combine original and augmented data
    final_x = np.concatenate([x_original] + augmented_x, axis=0)
    final_y = np.concatenate([y_original] + augmented_y, axis=0)
    final_status = np.concatenate([status_original] + augmented_status, axis=0)
    
    # Create augmented dataset object
    class AugmentedDataset:
        def __init__(self, x, y, status, x_mean, x_std):
            self.x = x
            self.y = y
            self.status = status
            self.x_mean = x_mean
            self.x_std = x_std
        
        def get_data(self):
            return self.x, self.y, self.status
        
        def get_mean_std(self):
            return self.x_mean, self.x_std
    
    return AugmentedDataset(final_x, final_y, final_status, 
                           dataset.x_mean, dataset.x_std)


def create_pretrained_bert_teacher(args, dataset):
    """
    Create a pre-trained BERT4NILM teacher model.
    This would typically be loaded from a checkpoint.
    """
    from model import BERT4NILM
    
    teacher = BERT4NILM(args)
    
    # Load pre-trained weights if available
    pretrained_path = f'pretrained_bert4nilm/{args.dataset_code}/best_acc_model.pth'
    if os.path.exists(pretrained_path):
        teacher.load_state_dict(torch.load(pretrained_path, map_location=args.device))
        print(f"Loaded pre-trained teacher from {pretrained_path}")
    else:
        print("Warning: No pre-trained teacher found. Training from scratch.")
    
    return teacher


def create_finetuned_bert_teacher(args, dataset, export_root):
    """
    Create or load a fine-tuned BERT4NILM teacher model.
    """
    from model import BERT4NILM
    
    teacher = BERT4NILM(args)
    
    # Load fine-tuned weights
    finetuned_path = os.path.join(export_root, 'best_acc_model.pth')
    if os.path.exists(finetuned_path):
        teacher.load_state_dict(torch.load(finetuned_path, map_location=args.device))
        teacher.is_finetuned = True
        print(f"Loaded fine-tuned teacher from {finetuned_path}")
    else:
        print("Warning: No fine-tuned teacher found. You need to train BERT4NILM first.")
    
    return teacher

# Add this function to the end of your utils.py file

def augment_nilm_data(dataset, factor=20, mask_prob=0.25):
    """
    Data augmentation for NILM following TinyBERT paper approach.
    Uses masking and replacement strategies.
    
    Args:
        dataset: Original NILM dataset
        factor: How many augmented samples per original sample
        mask_prob: Probability of masking/replacing values
    """
    x_original, y_original, status_original = dataset.get_data()
    
    augmented_x = []
    augmented_y = []
    augmented_status = []
    
    for _ in range(factor):
        x_aug = x_original.copy()
        
        # Apply masking/replacement
        mask = np.random.random(x_aug.shape) < mask_prob
        
        for i in range(len(x_aug)):
            if mask[i]:
                choice = np.random.random()
                if choice < 0.8:
                    # 80% - replace with noise
                    x_aug[i] = np.random.normal(0, 1)
                elif choice < 0.9:
                    # 10% - replace with random value from dataset
                    random_idx = np.random.randint(0, len(x_original))
                    x_aug[i] = x_original[random_idx]
                # 10% - keep original (no change needed)
        
        augmented_x.append(x_aug)
        augmented_y.append(y_original)
        augmented_status.append(status_original)
    
    # Combine original and augmented data
    final_x = np.concatenate([x_original] + augmented_x, axis=0)
    final_y = np.concatenate([y_original] + augmented_y, axis=0)
    final_status = np.concatenate([status_original] + augmented_status, axis=0)
    
    # Create augmented dataset object
    class AugmentedDataset:
        def __init__(self, x, y, status, x_mean, x_std):
            self.x = x
            self.y = y
            self.status = status
            self.x_mean = x_mean
            self.x_std = x_std
        
        def get_data(self):
            return self.x, self.y, self.status
        
        def get_mean_std(self):
            return self.x_mean, self.x_std
    
    return AugmentedDataset(final_x, final_y, final_status, 
                           dataset.x_mean, dataset.x_std)

class AugmentedDataset:
    def __init__(self, args, x, y, status, x_mean, x_std):
        self.args = args
        self.x, self.y, self.status = x, y, status
        self.x_mean, self.x_std = x_mean, x_std
        self.window_size = args.window_size
        self.window_stride = args.window_stride
        self.val_size = args.validation_size

    def get_data(self):
        return self.x, self.y, self.status

    def get_mean_std(self):
        return self.x_mean, self.x_std

    def get_datasets(self):
        val_end = int(self.val_size * len(self.x))
        val = NILMDataset(self.x[:val_end], self.y[:val_end], self.status[:val_end],
                          self.window_size, self.window_size)
        train = NILMDataset(self.x[val_end:], self.y[val_end:], self.status[val_end:],
                            self.window_size, self.window_stride)
        return train, val

    def get_bert_datasets(self, mask_prob=0.25):
        val_end = int(self.val_size * len(self.x))
        val = NILMDataset(self.x[:val_end], self.y[:val_end], self.status[:val_end],
                          self.window_size, self.window_size)
        train = BERTDataset(self.x[val_end:], self.y[val_end:], self.status[val_end:],
                            self.window_size, self.window_stride, mask_prob=mask_prob)
        return train, val
