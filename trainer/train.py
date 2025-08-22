import os
import sys
import time
import random
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.init as init
import torch.optim as optim
import torch.utils.data
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import argparse
import yaml

from utils import CTCLabelConverter, AttnLabelConverter, Averager
from dataset import hierarchical_dataset, AlignCollate, Batch_Balanced_Dataset
from model import Model
from test import validation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def count_parameters(model):
    print("Modules, Parameters")
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        param = parameter.numel()
        total_params+=param
        print(name, param)
    print(f"Total Trainable Params: {total_params}")
    return total_params

def train(opt, show_number = 2, amp=False):
    output_dir = f'./saved_models/{opt.experiment_name}'
    os.makedirs(output_dir, exist_ok=True)

    """ dataset preparation """
    if not opt.data_filtering_off:
        print('Filtering the images containing characters which are not in opt.character')
        print('Filtering the images whose label is longer than opt.batch_max_length')

    opt.select_data = opt.select_data.split('-')
    opt.batch_ratio = opt.batch_ratio.split('-')
    train_dataset = Batch_Balanced_Dataset(opt)

    log = open(f'./saved_models/{opt.experiment_name}/log_dataset.txt', 'a', encoding="utf8")
    AlignCollate_valid = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
    valid_dataset, valid_dataset_log = hierarchical_dataset(root=opt.valid_data, opt=opt)
    
    dataloader_kwargs = {
        'batch_size': min(32, opt.batch_size),
        'shuffle': True,
        'num_workers': int(opt.workers),
        'collate_fn': AlignCollate_valid,
        'pin_memory': True
    }
    if int(opt.workers) > 0:
        dataloader_kwargs['prefetch_factor'] = 512

    valid_loader = torch.utils.data.DataLoader(valid_dataset, **dataloader_kwargs)

    log.write(valid_dataset_log)
    print('-' * 80)
    log.write('-' * 80 + '\n')
    log.close()
    
    """ model configuration """
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character)
    else:
        converter = AttnLabelConverter(opt.character)
    opt.num_class = len(converter.character)

    if opt.rgb:
        opt.input_channel = 3
    model = Model(opt)
    print('model input parameters', opt.imgH, opt.imgW, opt.num_fiducial, opt.input_channel, opt.output_channel,
          opt.hidden_size, opt.num_class, opt.batch_max_length, opt.Transformation, opt.FeatureExtraction,
          opt.SequenceModeling, opt.Prediction)

    if opt.continue_model != '':
        print(f'loading pretrained model from {opt.continue_model}')
        if opt.FT:
            model.load_state_dict(torch.load(opt.continue_model, map_location=device), strict=False)
        else:
            model.load_state_dict(torch.load(opt.continue_model, map_location=device))
    
    model = torch.nn.DataParallel(model).to(device)
    model.train() 
    print("Model:")
    print(model)
    count_parameters(model)
    
    """ setup loss """
    if 'CTC' in opt.Prediction:
        criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)
    loss_avg = Averager()

    filtered_parameters = [p for p in model.parameters() if p.requires_grad]
    
    if opt.optim=='adam':
        optimizer = optim.Adam(filtered_parameters, lr=opt.lr)
    else:
        optimizer = optim.Adadelta(filtered_parameters, lr=opt.lr, rho=opt.rho, eps=opt.eps)
    print("Optimizer:")
    print(optimizer)

    """ final options """
    with open(f'./saved_models/{opt.experiment_name}/opt.txt', 'a', encoding="utf8") as opt_file:
        opt_log = '------------ Options -------------\n'
        args = vars(opt)
        for k, v in args.items():
            opt_log += f'{str(k)}: {str(v)}\n'
        opt_log += '---------------------------------------\n'
        print(opt_log)
        opt_file.write(opt_log)

    """ start training """
    start_iter = 0
    if opt.continue_model != '':
        try:
            start_iter = int(opt.continue_model.split('_')[-1].split('.')[0])
            print(f'continue to train, start_iter: {start_iter}')
        except:
            pass

    start_time = time.time()
    best_accuracy = -1
    best_norm_ED = 1
    i = start_iter

    scaler = GradScaler()
    t1= time.time()
        
    # --- ✅ CORRECTION : Remplacement de la boucle for par une boucle while ---
    while(True):
        # Obtenir un lot de données
        image_tensors, labels = train_dataset.get_batch()
        
        image = image_tensors.to(device)
        text, length = converter.encode(labels, batch_max_length=opt.batch_max_length)
        batch_size = image.size(0)

        if 'CTC' in opt.Prediction:
            preds = model(image, text).log_softmax(2)
            preds_size = torch.IntTensor([preds.size(1)] * batch_size)
            preds = preds.permute(1, 0, 2)
            cost = criterion(preds, text.to(device), preds_size.to(device), length.to(device))
        else:
            preds = model(image, text[:, :-1])
            target = text[:, 1:]
            cost = criterion(preds.view(-1, preds.shape[-1]), target.contiguous().view(-1))
        
        model.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip) 
        optimizer.step()
        loss_avg.add(cost)

        # validation part
        if (i + 1) % opt.valInterval == 0:
            elapsed_time = time.time() - start_time
            print(f'[{i+1}/{opt.num_iter}] Loss: {loss_avg.val():.4f}')
            loss_avg.reset()
            
            with open(f'./saved_models/{opt.experiment_name}/log_train.txt', 'a', encoding="utf8") as log:
                model.eval()
                with torch.no_grad():
                    valid_loss, current_accuracy, current_norm_ED, preds, confidence_score, labels, infer_time, length_of_data = validation(
                        model, criterion, valid_loader, converter, opt, device)
                model.train()

                loss_log = f'[{i+1}/{opt.num_iter}] Valid loss: {valid_loss:0.5f}, Elapsed_time: {elapsed_time:0.5f}'
                current_model_log = f'{"Current_accuracy":17s}: {current_accuracy:0.3f}, {"Current_norm_ED":17s}: {current_norm_ED:0.4f}'

                if current_accuracy > best_accuracy:
                    best_accuracy = current_accuracy
                    torch.save(model.state_dict(), f'./saved_models/{opt.experiment_name}/best_accuracy.pth')
                if current_norm_ED < best_norm_ED:
                    best_norm_ED = current_norm_ED
                    torch.save(model.state_dict(), f'./saved_models/{opt.experiment_name}/best_norm_ED.pth')
                
                best_model_log = f'{"Best_accuracy":17s}: {best_accuracy:0.3f}, {"Best_norm_ED":17s}: {best_norm_ED:0.4f}'
                loss_model_log = f'{loss_log}\n{current_model_log}\n{best_model_log}'
                print(loss_model_log)
                log.write(loss_model_log + '\n')

                dashed_line = '-' * 80
                head = f'{"Ground Truth":25s} | {"Prediction":25s} | Confidence Score & T/F'
                predicted_result_log = f'{dashed_line}\n{head}\n{dashed_line}\n'
                for gt, pred, confidence in zip(labels[:5], preds[:5], confidence_score[:5]):
                    if 'Attn' in opt.Prediction:
                        gt = gt[:gt.find('[s]')]
                        pred = pred[:pred.find('[s]')]
                    predicted_result_log += f'{gt:25s} | {pred:25s} | {confidence:0.4f}\t{str(pred == gt)}\n'
                predicted_result_log += f'{dashed_line}'
                print(predicted_result_log)
                log.write(predicted_result_log + '\n')
        
        if (i + 1) == opt.num_iter:
            print('end the training')
            sys.exit()
        
        i += 1
    # --- Fin de la correction ---

# Bloc principal pour exécution directe
if __name__ == "__main__":
    
    class Config:
        def __init__(self, d):
            self.__dict__.update(d)
            defaults = {
                'rgb': False, 'new_prediction': False, 'FT': True, 'optim': 'adadelta',
                'lr': 1.0, 'beta1': 0.9, 'rho': 0.95, 'eps': 1e-8,
                'grad_clip': 5, 'valInterval': 2000, 'num_iter': 300000,'sensitive': True,
                'batch_max_length': 25, 'contrast_adjust': 0.0, 'PAD': False
            }
            for key, value in defaults.items():
                if not hasattr(self, key):
                    setattr(self, key, value)

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Chemin du fichier de configuration YAML')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf8') as f:
        config_dict = yaml.safe_load(f)
    
    opt = Config(config_dict)
    
    if not os.path.exists(f'./saved_models/{opt.experiment_name}'):
        os.makedirs(f'./saved_models/{opt.experiment_name}')

    train(opt)
