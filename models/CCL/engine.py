import os
import numpy as np
from tqdm import tqdm
from sksurv.metrics import concordance_index_censored
import torch
import torch.optim
import copy
import torch.nn.parallel
from torch.cuda.amp import GradScaler, autocast
from Feature_prototype_en import FeaturePrototypeLibrary  
import torch
import torch.nn as nn
import torch.nn.functional as F
class EarlyStopping:
    """
    when validation performance does not improve for a given number of epochs
    """
    def __init__(self, patience=10, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        参数:
            patience (int): epoch  without improvement after which training will be stopped.
            verbose (bool): if True, print message for performance improvement and early stopping
            path (str): checkpoint PATH to save model checkpoint
            trace_func (function): print
            delta (float): if performance improvement is less than delta, early stopping
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_score_max = float('-inf')
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        
    def __call__(self, val_score, model):
        """

        parameters:
            val_score (float): 
            model (torch.nn.Module)
        """
        score = val_score
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            

class Engine(object):
    def __init__(self, args, results_dir, fold):
        self.args = args
        self.results_dir = results_dir
        self.fold = fold
        # initialize prototype library
        self.prototype_library = None
        # tensorboard
        if args.log_data:
            from tensorboardX import SummaryWriter
            writer_dir = os.path.join(results_dir, 'fold_' + str(fold))
            if not os.path.isdir(writer_dir):
                os.mkdir(writer_dir)
            self.writer = SummaryWriter(writer_dir, flush_secs=15)
        self.best_score = 0
        self.best_epoch = 0
        self.filename_best = None


    def learning(self, model, train_loader, val_loader, criterion, optimizer, scheduler):
        # init early stopping
        early_stopping = EarlyStopping(patience=15, verbose=True, path=f'best_model_fold_{self.fold}.pt')

        if torch.cuda.is_available():
            model = model.cuda()

        if self.args.resume is not None:
            if os.path.isfile(self.args.resume):
                print("=> loading checkpoint '{}'".format(self.args.resume))
                checkpoint = torch.load(self.args.resume)
                self.best_score = checkpoint['best_score']
                model.load_state_dict(checkpoint['state_dict'])
                # load prototype library
                if 'prototype_library' in checkpoint:
                    self.prototype_library = checkpoint['prototype_library']
                print("=> loaded checkpoint (score: {})".format(checkpoint['best_score']))
            else:
                print("=> no checkpoint found at '{}'".format(self.args.resume))

        if self.args.evaluate:
            # self.validate(val_loader, model, criterion)
            _,c_index,_ = validate_survival_coattn_prototype(val_loader, model, criterion)
            return

        # epoch interval create prototype library
        prototype_create_interval = 1
        self.prototype_library = FeaturePrototypeLibrary(num_classes=self.args.n_classes, prototypes_per_class=self.args.prototypes_per_class)
        load_FeaturePrototypeLibrary = False

        previous_libraries = []
        max_versions = 3  # multiple versions

        for epoch in range(self.args.num_epoch):
            self.epoch = epoch
            
            
            if epoch == 0 and load_FeaturePrototypeLibrary==False: 
                print(f"Epoch {epoch+1}: creating FeaturePrototypeLibrary...")
                self.prototype_library = FeaturePrototypeLibrary_create(
                    epoch, model, train_loader, self.args.n_classes, self.args,self.fold
                )
                
            elif epoch == 0 and load_FeaturePrototypeLibrary==True:
                prototype_path = ''
                self.prototype_library = self.prototype_library.load(prototype_path)
   

            if epoch % prototype_create_interval ==0 and epoch > 0:
                    if self.args.update_method == 'create':
                        self.prototype_library = FeaturePrototypeLibrary_create(
                                epoch, model, train_loader, self.args.n_classes, self.args,self.fold
                            )
                    if self.args.update_method == 'basic':
                        self.prototype_library = FeaturePrototypeLibrary_update(
                            epoch=epoch,
                            library=self.prototype_library,
                            model=model,
                            loader=train_loader,
                            n_classes=self.args.n_classes,
                            args=self.args,
                            fold = self.fold
                        )
                    elif self.args.update_method == 'incremental':
                        self.prototype_library = FeaturePrototypeLibrary_update_incremental(
                            epoch=epoch,
                            library=self.prototype_library,
                            model=model,
                            loader=train_loader,
                            n_classes=self.args.n_classes,
                            args=self.args,
                            fold = self.fold
                        )
                    elif self.args.update_method == 'alignment':
                        prev_lib = previous_libraries[-1] if previous_libraries else None
                        self.prototype_library = FeaturePrototypeLibrary_update_with_alignment(
                            epoch=epoch,
                            library=self.prototype_library,
                            model=model,
                            loader=train_loader,
                            n_classes=self.args.n_classes,
                            args=self.args,
                            previous_library=prev_lib,
                            fold = self.fold
                        )
                    elif self.args.update_method == 'multi_version':
                        self.prototype_library = FeaturePrototypeLibrary_update_multi_version(
                            epoch=epoch,
                            library=self.prototype_library,
                            model=model,
                            loader=train_loader,
                            n_classes=self.args.n_classes,
                            args=self.args,
                            previous_libraries=previous_libraries,
                            fold = self.fold
                        )
                    
                        # update the previous libraries
                        previous_libraries.append(copy.deepcopy(self.prototype_library))
                        if len(previous_libraries) > max_versions:
                            previous_libraries.pop(0)

            if epoch < self.args.warm_epoch:
                train_loop_coattn_prototype(self.prototype_library,epoch, model, train_loader, criterion,optimizer,n_classes=self.args.n_classes,args=self.args)
            elif epoch >= self.args.warm_epoch and epoch < 15:
                train_loop_survival_coattn_prototype(self.prototype_library,epoch, model, train_loader, criterion,optimizer,n_classes=self.args.n_classes,args=self.args)
            else:
                train_loop_coattn_prototype(self.prototype_library,epoch, model, train_loader, criterion,optimizer,n_classes=self.args.n_classes,args=self.args)

            

            _,c_index,_ = validate_survival_coattn_prototype(self.prototype_library,epoch, model, val_loader,criterion, n_classes=self.args.n_classes,args=self.args)
            
            # save_checkpoint with best c_index
            is_best = c_index > self.best_score
            if is_best:
                self.best_score = c_index
                self.best_epoch = self.epoch
                self.save_checkpoint({
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'best_score': self.best_score,
                    'prototype_library': self.prototype_library
                })
            
            print(' *** best c-index={:.4f} at epoch {}'.format(self.best_score, self.best_epoch))
            

            early_stopping(c_index, model)
            if early_stopping.early_stop:
                print("Early stopping triggered!")
                break
            
            if scheduler is not None:
                scheduler.step()
            print('>')

        return self.best_score, self.best_epoch

    def save_checkpoint(self, state):
        if self.filename_best is not None:
            os.remove(self.filename_best)
        self.filename_best = os.path.join(self.results_dir,
                                          'fold_' + str(self.fold),
                                          'model_best_{score:.4f}_{epoch}.pth.tar'.format(
                                              score=state['best_score'], epoch=state['epoch']))
        print('save best model {filename}'.format(filename=self.filename_best))
        torch.save(state, self.filename_best)


def FeaturePrototypeLibrary_create(epoch, model, loader, n_classes, args,fold):

    model.eval()
    # torch.cuda.empty_cache()
    
    library = FeaturePrototypeLibrary(num_classes=n_classes, prototypes_per_class=args.prototypes_per_class)
    all_features = []
    all_labels = []
    all_paths = []

    val_bar = tqdm(loader, desc='Feature Extraction for Prototype Library')
    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c, path) in enumerate(val_bar):
        try:
            data_WSI = data_WSI.cuda()
            data_omic1 = data_omic1.float().cuda()
            data_omic2 = data_omic2.float().cuda()
            data_omic3 = data_omic3.float().cuda()
            data_omic4 = data_omic4.float().cuda()
            data_omic5 = data_omic5.float().cuda()
            data_omic6 = data_omic6.float().cuda()
            label = label.long().cuda()
            c = c.float().cuda()
            data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
            data_omic = data_omic.unsqueeze(0)
            data_WSI = data_WSI.unsqueeze(0)
            with torch.no_grad():
                # get features
                features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)
                features = features.unsqueeze(0) if len(features.shape) == 1 else features  # 确保二维

            all_features.extend(features.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_paths.extend(path)
        except  Exception as e:
            print(f"An error occurred: {e}")
            print(f"Error occurred at path: {path}")
            


    all_features = np.array(all_features)
    all_features = torch.from_numpy(all_features).float()
    all_labels = torch.tensor(all_labels, dtype=torch.long)
    library.create(all_features, all_labels, all_paths)
    os.makedirs(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold)), exist_ok=True)

    library.save(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold),f"prototype_library_epoch_{epoch}.pt"))
    
    print(f"Epoch {epoch} prototype_library created, n_classes: {n_classes}, prototypes_per_class: {args.prototypes_per_class}")
    return library


def train_loop_survival_coattn_prototype(FeaturePrototype_Library, epoch, model, loader,criterion, optimizer, n_classes, 
                                        writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, args=None):
    """train loop with prototype and survival loss"""
    # torch.cuda.empty_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.train()
    train_loss_surv, train_loss = 0., 0.
    train_recon_loss, train_encode_wsi_loss, train_align_loss = 0., 0., 0.
    train_kl_wsi, train_kl_omic, train_kl_joint, train_kl_omic_componet = 0., 0., 0., 0.

    stage = 'warmup' if epoch < args.warm_epoch else 'jointly'
    print('\n')
    
    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    all_risk_wsi_scores = np.zeros((len(loader)))
    
    train_bar = tqdm(loader)
    train_bar.set_description('Train')
    scaler = GradScaler()

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, 
                    label, event_time, c, path) in enumerate(train_bar):
        with autocast():
            try:
                data_WSI = data_WSI.to(device)
                data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
                data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
                data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
                data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
                data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
                data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
                label = label.type(torch.LongTensor).to(device)
                c = c.type(torch.FloatTensor).to(device)
                data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
                data_omic = data_omic.unsqueeze(0)
                data_WSI = data_WSI.unsqueeze(0)

                kld_value = args.annealing_agent() if hasattr(args, 'annealing_agent') else 0.5
                
                if args.generator:
                    features, all_loss = model.forward_prototype(
                        stage=stage, train=True, label=label, c=c,
                        x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2,
                        x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6
                    )
                else:
                    features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='train', label=label, c=c)
                
                # compare features with prototype library
                logits = FeaturePrototype_Library.compare_exp(features, explain=False)
                hazards = torch.sigmoid(logits)
                S = torch.cumprod(1 - hazards, dim=1)

                survey_loss = criterion[0](hazards=hazards, S=S, Y=label, c=c)
                fp_loss  = criterion[2](features, 
                            label,
                            FeaturePrototype_Library.prototype_library,
                            FeaturePrototype_Library.prototype_ids,
                            FeaturePrototype_Library.wanderer_library,
                            FeaturePrototype_Library.wanderer_ids)

                
                if reg_fn is None:
                    loss_reg = 0
                else:
                    loss_reg = reg_fn(model) * lambda_reg
                
                loss = survey_loss + loss_reg +0.3*fp_loss
                
                if args.generator:
                    loss += all_loss['recon_loss'] + all_loss['encode_wsi_loss'] * args.beta + \
                            all_loss['align_loss'] * args.alpha + \
                            (all_loss['kl_wsi'] + all_loss['kl_omic_componet'] + 
                             all_loss['kl_omic'] + all_loss['kl_joint']) * kld_value * 0.1
                    all_risk_wsi_scores[batch_idx] = all_loss['risk_wsi']

                risk = -torch.sum(S, dim=1).detach().cpu().numpy()
                all_risk_scores[batch_idx] = risk
                all_censorships[batch_idx] = c.item()
                all_event_times[batch_idx] = event_time
                
                train_loss_surv += survey_loss.item()
                if args.generator:
                    train_recon_loss += all_loss['recon_loss'].item()
                    train_encode_wsi_loss += all_loss['encode_wsi_loss'].item()
                    train_align_loss += all_loss['align_loss'].item()
                    train_kl_wsi += all_loss['kl_wsi'].item()
                    train_kl_omic += all_loss['kl_omic'].item()
                    train_kl_joint += all_loss['kl_joint'].item()
                    train_kl_omic_componet += all_loss['kl_omic_componet'].item()

                train_loss += loss.item()

                if (batch_idx + 1) % 100 == 0:
                    train_batch_str = 'batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                        batch_idx, loss.item(), label.item(), float(event_time), float(risk))
                    os.makedirs(args.writer_dir, exist_ok=True)
                    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
                        f.write(train_batch_str + '\n')
                
                # gradient accumulation
                loss = loss / gc
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % gc == 0:
                    scaler.step(optimizer)
                    optimizer.zero_grad()
                    if hasattr(args, 'annealing_agent'):
                        args.annealing_agent.step()
                    scaler.update()
                    # # torch.cuda.empty_cache()
                
                train_bar.set_description('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                    batch_idx, train_loss / (batch_idx + 1), label.item(), float(event_time), float(risk)))
            except Exception as e:
                print(f"Training skip {path}: {str(e)}")
                torch.cuda.empty_cache()

    # calculate loss
    train_loss_surv /= len(loader)
    if args.generator:
        train_recon_loss /= len(loader)
        train_encode_wsi_loss /= len(loader)
        train_align_loss /= len(loader)
        train_kl_wsi /= len(loader)
        train_kl_omic /= len(loader)
        train_kl_joint /= len(loader)
        train_kl_omic_componet /= len(loader)

    train_loss /= len(loader)
    
    try:
        c_index_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_train = 0.0
    
    try:
        c_index_wsi_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_wsi_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_wsi_train = 0.0

    if args.generator:
        train_epoch_str = 'Epoch: {}, train_loss_surv: {:.4f}, train_recon_loss: {:.4f}, ' \
                          'train_encode_wsi_loss: {:.4f}, train_align_loss: {:.4f}, ' \
                          'train_kl_wsi: {:.4f}, train_kl_omic: {:.4f}, ' \
                          'train_kl_omic_componet: {:.4f}, train_kl_joint: {:.4f}, ' \
                          'train_loss: {:.4f}, train_c_index: {:.4f}'.format(
                              epoch, train_loss_surv, train_recon_loss, train_encode_wsi_loss,
                              train_align_loss, train_kl_wsi, train_kl_omic,
                              train_kl_omic_componet, train_kl_joint, train_loss, c_index_train)
        acc_str = 'c_index_wsi_train: {:.4f}'.format(c_index_wsi_train)
    else:
        train_epoch_str = 'Train-Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(
            epoch, train_loss_surv, train_loss, c_index_train)
        acc_str = ''
    
    print(train_epoch_str)
    print(acc_str)
    os.makedirs(args.writer_dir, exist_ok=True)
    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(train_epoch_str + '\n')
        f.write(acc_str + '\n')

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index_train, epoch)

        if args.generator:
            writer.add_scalar('train/recon_loss', train_recon_loss, epoch)
            writer.add_scalar('train/encode_wsi_loss', train_encode_wsi_loss, epoch)
            writer.add_scalar('train/align_loss', train_align_loss, epoch)
            writer.add_scalar('train/kl_wsi', train_kl_wsi, epoch)
            writer.add_scalar('train/kl_omic', train_kl_omic, epoch)
            writer.add_scalar('train/kl_joint', train_kl_joint, epoch)

def train_loop_coattn_prototype(FeaturePrototype_Library, epoch, model, loader, criterion, optimizer, n_classes, 
                                        writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, args=None):
    """train with prototype not calculate train_loss_surv"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.train()
    train_loss_surv = 0.0  
    train_loss = 0.
    train_recon_loss, train_encode_wsi_loss, train_align_loss = 0., 0., 0.
    train_kl_wsi, train_kl_omic, train_kl_joint, train_kl_omic_componet = 0., 0., 0., 0.

    stage = 'warmup' if epoch < args.warm_epoch else 'jointly'
    print('\n')
    
    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    all_risk_wsi_scores = np.zeros((len(loader)))
    
    train_bar = tqdm(loader)
    train_bar.set_description('Train')
    scaler = GradScaler()

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, 
                    label, event_time, c, path) in enumerate(train_bar):
        with autocast():
            try:
                data_WSI = data_WSI.to(device)
                data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
                data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
                data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
                data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
                data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
                data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
                label = label.type(torch.LongTensor).to(device)
                c = c.type(torch.FloatTensor).to(device)
                data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
                data_omic = data_omic.unsqueeze(0)
                data_WSI = data_WSI.unsqueeze(0)
                
                
                kld_value = args.annealing_agent() if hasattr(args, 'annealing_agent') else 0.5
                
                if args.generator:
                    features, all_loss = model.forward_prototype(
                        stage=stage, train=True, label=label, c=c,
                        x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2,
                        x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6
                    )
                else:
                    features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='train', label=label, c=c)
                
                # compare features with prototype library
                logits = FeaturePrototype_Library.compare_exp(features, explain=False)

                hazards = torch.sigmoid(logits)
                S = torch.cumprod(1 - hazards, dim=1)


                fp_loss  = criterion[2](features, 
                            label,
                            FeaturePrototype_Library.prototype_library,
                            FeaturePrototype_Library.prototype_ids,
                            FeaturePrototype_Library.wanderer_library,
                            FeaturePrototype_Library.wanderer_ids)

                
                if reg_fn is None:
                    loss_reg = 0
                else:
                    loss_reg = reg_fn(model) * lambda_reg
                

                loss = loss_reg + 0.3 * fp_loss
                
                if args.generator:
                    loss += all_loss['recon_loss'] + all_loss['encode_wsi_loss'] * args.beta + \
                            all_loss['align_loss'] * args.alpha + \
                            (all_loss['kl_wsi'] + all_loss['kl_omic_componet'] + 
                             all_loss['kl_omic'] + all_loss['kl_joint']) * kld_value * 0.1
                    all_risk_wsi_scores[batch_idx] = all_loss['risk_wsi']

                risk = -torch.sum(S, dim=1).detach().cpu().numpy()
                all_risk_scores[batch_idx] = risk
                all_censorships[batch_idx] = c.item()
                all_event_times[batch_idx] = event_time
                

                if args.generator:
                    train_recon_loss += all_loss['recon_loss'].item()
                    train_encode_wsi_loss += all_loss['encode_wsi_loss'].item()
                    train_align_loss += all_loss['align_loss'].item()
                    train_kl_wsi += all_loss['kl_wsi'].item()
                    train_kl_omic += all_loss['kl_omic'].item()
                    train_kl_joint += all_loss['kl_joint'].item()
                    train_kl_omic_componet += all_loss['kl_omic_componet'].item()

                train_loss += loss.item()

                if (batch_idx + 1) % 100 == 0:
                    train_batch_str = 'batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                        batch_idx, loss.item(), label.item(), float(event_time), float(risk))
                    os.makedirs(args.writer_dir, exist_ok=True)
                    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
                        f.write(train_batch_str + '\n')
                
                # grant gradient
                loss = loss / gc
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % gc == 0:
                    scaler.step(optimizer)
                    optimizer.zero_grad()
                    if hasattr(args, 'annealing_agent'):
                        args.annealing_agent.step()
                    scaler.update()
                
                train_bar.set_description('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                    batch_idx, train_loss / (batch_idx + 1), label.item(), float(event_time), float(risk)))
            except Exception as e:
                print(f"Training skip {path}: {str(e)}")
                torch.cuda.empty_cache()

    # calculate loss
    if args.generator:
        train_recon_loss /= len(loader)
        train_encode_wsi_loss /= len(loader)
        train_align_loss /= len(loader)
        train_kl_wsi /= len(loader)
        train_kl_omic /= len(loader)
        train_kl_joint /= len(loader)
        train_kl_omic_componet /= len(loader)

    train_loss /= len(loader)
    
    try:
        c_index_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_train = 0.0
    
    try:
        c_index_wsi_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_wsi_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_wsi_train = 0.0

    if args.generator:
        train_epoch_str = 'Epoch: {}, train_loss_surv: {:.4f}, train_recon_loss: {:.4f}, ' \
                          'train_encode_wsi_loss: {:.4f}, train_align_loss: {:.4f}, ' \
                          'train_kl_wsi: {:.4f}, train_kl_omic: {:.4f}, ' \
                          'train_kl_omic_componet: {:.4f}, train_kl_joint: {:.4f}, ' \
                          'train_loss: {:.4f}, train_c_index: {:.4f}'.format(
                              epoch, train_loss_surv, train_recon_loss, train_encode_wsi_loss,
                              train_align_loss, train_kl_wsi, train_kl_omic,
                              train_kl_omic_componet, train_kl_joint, train_loss, c_index_train)
        acc_str = 'c_index_wsi_train: {:.4f}'.format(c_index_wsi_train)
    else:
        train_epoch_str = 'Train-Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(
            epoch, train_loss_surv, train_loss, c_index_train)
        acc_str = ''
    
    print(train_epoch_str)
    print(acc_str)
    os.makedirs(args.writer_dir, exist_ok=True)
    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(train_epoch_str + '\n')
        f.write(acc_str + '\n')

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index_train, epoch)

        if args.generator:
            writer.add_scalar('train/recon_loss', train_recon_loss, epoch)
            writer.add_scalar('train/encode_wsi_loss', train_encode_wsi_loss, epoch)
            writer.add_scalar('train/align_loss', train_align_loss, epoch)
            writer.add_scalar('train/kl_wsi', train_kl_wsi, epoch)
            writer.add_scalar('train/kl_omic', train_kl_omic, epoch)
            writer.add_scalar('train/kl_joint', train_kl_joint, epoch)

def train_loop_survival_coattn(FeaturePrototype_Library, epoch, model, loader, criterion, optimizer, n_classes, 
                                        writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16, args=None):
    """train with survival loss"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.train()
    train_loss_surv, train_loss = 0., 0.

    train_recon_loss, train_encode_wsi_loss, train_align_loss = 0., 0., 0.
    train_kl_wsi, train_kl_omic, train_kl_joint, train_kl_omic_componet = 0., 0., 0., 0.

    stage = 'warmup' if epoch < args.warm_epoch else 'jointly'
    print('\n')
    
    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    all_risk_wsi_scores = np.zeros((len(loader)))
    
    train_bar = tqdm(loader)
    train_bar.set_description('Train')
    scaler = GradScaler()

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, 
                    label, event_time, c, path) in enumerate(train_bar):
        with autocast():
            try:
                data_WSI = data_WSI.to(device)
                data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
                data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
                data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
                data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
                data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
                data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
                label = label.type(torch.LongTensor).to(device)
                c = c.type(torch.FloatTensor).to(device)
                data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
                data_omic = data_omic.unsqueeze(0)
                data_WSI = data_WSI.unsqueeze(0)
                

                kld_value = args.annealing_agent() if hasattr(args, 'annealing_agent') else 0.5
                
                if args.generator:

                    features, all_loss = model.forward_prototype(
                        stage=stage, train=True, label=label, c=c,
                        x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2,
                        x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6
                    )
                else:
                    features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='train', label=label, c=c)
                

                logits = FeaturePrototype_Library.compare_exp(features, explain=False)
                hazards = torch.sigmoid(logits)
                S = torch.cumprod(1 - hazards, dim=1)


                survey_loss = criterion[0](hazards=hazards, S=S, Y=label, c=c)
                
                if reg_fn is None:
                    loss_reg = 0
                else:
                    loss_reg = reg_fn(model) * lambda_reg
                

                loss = survey_loss + loss_reg
                

                if args.generator:
                    all_risk_wsi_scores[batch_idx] = all_loss.get('risk_wsi', 0)


                risk = -torch.sum(S, dim=1).detach().cpu().numpy()
                all_risk_scores[batch_idx] = risk
                all_censorships[batch_idx] = c.item()
                all_event_times[batch_idx] = event_time
                

                train_loss_surv += survey_loss.item()
                train_loss += loss.item()

                if (batch_idx + 1) % 100 == 0:
                    train_batch_str = 'batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                        batch_idx, loss.item(), label.item(), float(event_time), float(risk))
                    os.makedirs(args.writer_dir, exist_ok=True)
                    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
                        f.write(train_batch_str + '\n')
                

                loss = loss / gc
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % gc == 0:
                    scaler.step(optimizer)
                    optimizer.zero_grad()
                    if hasattr(args, 'annealing_agent'):
                        args.annealing_agent.step()
                    scaler.update()
                
                train_bar.set_description('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                    batch_idx, train_loss / (batch_idx + 1), label.item(), float(event_time), float(risk)))
            except Exception as e:
                print(f"Training skip {path}: {str(e)}")
                torch.cuda.empty_cache()


    train_loss_surv /= len(loader)
    train_loss /= len(loader)
    
    try:
        c_index_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_train = 0.0
    
    try:
        c_index_wsi_train = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_wsi_scores, tied_tol=1e-08
        )[0]
    except:
        c_index_wsi_train = 0.0

    if args.generator:
        train_epoch_str = 'Epoch: {}, train_loss_surv: {:.4f}, ' \
                          'train_loss: {:.4f}, train_c_index: {:.4f}'.format(
                              epoch, train_loss_surv, train_loss, c_index_train)
        acc_str = 'c_index_wsi_train: {:.4f}'.format(c_index_wsi_train)
    else:
        train_epoch_str = 'Train-Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(
            epoch, train_loss_surv, train_loss, c_index_train)
        acc_str = ''
    
    print(train_epoch_str)
    print(acc_str)
    os.makedirs(args.writer_dir, exist_ok=True)
    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(train_epoch_str + '\n')
        f.write(acc_str + '\n')

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index_train, epoch)



def validate_survival_coattn_prototype(FeaturePrototype_Library, epoch, model, loader,criterion, n_classes, 
                                      early_stopping=None, monitor_cindex=None, writer=None, loss_fn=None, 
                                      reg_fn=None, lambda_reg=0., results_dir=None, args=None):
    # torch.cuda.empty_cache()
    model.eval()
    val_loss_surv, val_loss = 0., 0.

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    all_risk_wsi_scores = np.zeros((len(loader)))

    slide_ids = loader.dataset.slide_data['slide_id']
    patient_results = {}
    val_bar = tqdm(loader)
    val_bar.set_description('Validation')

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, 
                    label, event_time, c, path) in enumerate(val_bar):
        try:
            data_WSI = data_WSI.cuda()
            data_omic1 = data_omic1.type(torch.FloatTensor).cuda()
            data_omic2 = data_omic2.type(torch.FloatTensor).cuda()
            data_omic3 = data_omic3.type(torch.FloatTensor).cuda()
            data_omic4 = data_omic4.type(torch.FloatTensor).cuda()
            data_omic5 = data_omic5.type(torch.FloatTensor).cuda()
            data_omic6 = data_omic6.type(torch.FloatTensor).cuda()
            label = label.type(torch.LongTensor).cuda()
            c = c.type(torch.FloatTensor).cuda()

            slide_id = slide_ids.iloc[batch_idx]
            data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
            data_omic = data_omic.unsqueeze(0)
            data_WSI = data_WSI.unsqueeze(0)
            with torch.no_grad():
                if args.generator:
                    features, all_loss = model.forward_prototype(
                        train=False, label=label, c=c,
                        x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2,
                        x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6
                    )
                else:
                    features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)


            logits = FeaturePrototype_Library.compare_exp(features, explain=False)
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            
            survey_loss = criterion[0](hazards=hazards, S=S, Y=label, c=c)
            
            if reg_fn is None:
                loss_reg = 0
            else:
                loss_reg = reg_fn(model) * lambda_reg
            
            loss = survey_loss + loss_reg

            risk = -torch.sum(S, dim=1).cpu().numpy()
            all_risk_scores[batch_idx] = risk
            all_censorships[batch_idx] = c.cpu().numpy()
            all_event_times[batch_idx] = event_time
            
            patient_results.update({
                slide_id: {
                    'slide_id': np.array(slide_id), 
                    'risk': risk, 
                    'disc_label': label.item(), 
                    'survival': event_time.item(), 
                    'censorship': c.item()
                }
            })

            val_loss_surv += survey_loss.item()
            val_loss += loss.item()
            
            val_bar.set_description('Val-batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}'.format(
                batch_idx, loss.item(), label.item(), float(event_time), float(risk)))
        except Exception as e:
            print(f"Validation skip {path}: {str(e)}")
            torch.cuda.empty_cache()

    val_loss_surv /= len(loader)
    val_loss /= len(loader)

    try:
        c_index = concordance_index_censored(
            (1 - all_censorships).astype(bool),
            all_event_times, all_risk_scores, tied_tol=1e-08
        )[0]
    except:
        c_index = 0.0

    if args.generator:
        val_epoch_str = 'Epoch: {}, c_index: {:.4f}'.format(epoch, c_index)
    else:
        val_epoch_str = 'Epoch: {}, val_loss_surv: {:.4f}, val_loss: {:.4f}, c_index: {:.4f}'.format(
            epoch, val_loss_surv, val_loss, c_index)
    
    print(val_epoch_str)
    
    with open(os.path.join(args.writer_dir, 'log.txt'), 'a') as f:
        f.write(val_epoch_str + '\n')
    
    if writer:
        writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/c-index', c_index, epoch)

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss_surv, model, 
                      ckpt_name=os.path.join(results_dir, f"minloss_checkpoint.pt"))
        
        if early_stopping.early_stop:
            print("Early stopping")
            return patient_results, c_index, True

    return patient_results, c_index, False



import os
from tqdm import tqdm
import torch

def FeaturePrototypeLibrary_update(epoch,library, model, loader, n_classes, args,fold, previous_epoch=None):

    model.eval()
    # torch.cuda.empty_cache()

    new_features = []
    new_labels = []
    new_paths = []

    val_bar = tqdm(loader, desc='Feature Extraction for Prototype Update')
    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c, path) in enumerate(val_bar):

        data_WSI = data_WSI.cuda()
        data_omic1 = data_omic1.float().cuda()
        data_omic2 = data_omic2.float().cuda()
        data_omic3 = data_omic3.float().cuda()
        data_omic4 = data_omic4.float().cuda()
        data_omic5 = data_omic5.float().cuda()
        data_omic6 = data_omic6.float().cuda()
        label = label.long().cuda()
        c = c.float().cuda()
        data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
        data_omic = data_omic.unsqueeze(0)
        data_WSI = data_WSI.unsqueeze(0)
        with torch.no_grad():
            # get features
            features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)
            features = features.unsqueeze(0) if len(features.shape) == 1 else features  # 确保二维

        new_features.extend(features.cpu().numpy())
        new_labels.extend(label.cpu().numpy())
        new_paths.extend(path)

    new_features = torch.tensor(new_features, dtype=torch.float32)
    new_labels = torch.tensor(new_labels, dtype=torch.long)
    
    # update the library
    library.update(
        new_features=new_features,
        new_labels=new_labels,
        new_paths=new_paths,
        threshold=args.update_threshold,
        strategy=args.update_strategy
    )
    

    os.makedirs(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold)), exist_ok=True)

    library.save(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold),f"prototype_library_epoch_{epoch}.pt"))
    

    
    print(f"Epoch {epoch} prototype_library updated, number of prototypes: {library.current_id}, "
          f"update_strategy: {args.update_strategy}, update_threshold: {args.update_threshold}")
    

    if args.visualize_prototypes:
        plt = library.visualize()
        plt.savefig(os.path.join(args.prototype_dir, f"prototypes_epoch_{epoch}.png"))
        plt.close()
    
    return library


import os
from tqdm import tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

def FeaturePrototypeLibrary_update_incremental(epoch, library, model, loader, n_classes, args,fold, previous_epoch=None):

    model.eval()
    

    new_features = []
    new_labels = []
    new_paths = []

    val_bar = tqdm(loader, desc='Feature Extraction for Prototype Update')
    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c, path) in enumerate(val_bar):
        try:

            data_WSI = data_WSI.cuda()
            data_omic1 = data_omic1.float().cuda()
            data_omic2 = data_omic2.float().cuda()
            data_omic3 = data_omic3.float().cuda()
            data_omic4 = data_omic4.float().cuda()
            data_omic5 = data_omic5.float().cuda()
            data_omic6 = data_omic6.float().cuda()
            label = label.long().cuda()
            c = c.float().cuda()
            data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
            data_omic = data_omic.unsqueeze(0)
            data_WSI = data_WSI.unsqueeze(0)
            with torch.no_grad():
                features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)
            
                features = features.unsqueeze(0) if len(features.shape) == 1 else features  # 确保二维

            new_features.extend(features.cpu().numpy())
            new_labels.extend(label.cpu().numpy())
            new_paths.extend(path)
        except Exception as e:
            print(e)
            print(path)

    new_features = torch.tensor(new_features, dtype=torch.float32)
    new_labels = torch.tensor(new_labels, dtype=torch.long)
    

    library.update_incremental(
        new_features=new_features,
        new_labels=new_labels,
        new_paths=new_paths,
        threshold=args.update_threshold,
        decay=args.incremental_decay 
    )
    

    os.makedirs(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold)), exist_ok=True)

    library.save(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold),f"prototype_library_epoch_{epoch}.pt"))

    
    print(f"Epoch {epoch} prototype_library updated, number of prototypes: {library.current_id}, "
          f"incremental_decay: {args.incremental_decay}, update_threshold: {args.update_threshold}")
    
    return library

def FeaturePrototypeLibrary_update_with_alignment(epoch, library, model, loader, n_classes, args, fold,previous_library=None):

    model.eval()
    

    new_features = []
    new_labels = []
    new_paths = []

    val_bar = tqdm(loader, desc='Feature Extraction for Prototype Update')
    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c, path) in enumerate(val_bar):

        data_WSI = data_WSI.cuda()
        data_omic1 = data_omic1.float().cuda()
        data_omic2 = data_omic2.float().cuda()
        data_omic3 = data_omic3.float().cuda()
        data_omic4 = data_omic4.float().cuda()
        data_omic5 = data_omic5.float().cuda()
        data_omic6 = data_omic6.float().cuda()
        label = label.long().cuda()
        c = c.float().cuda()
        data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
        data_omic = data_omic.unsqueeze(0)
        data_WSI = data_WSI.unsqueeze(0)
        with torch.no_grad():

            features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)
        
            features = features.unsqueeze(0) if len(features.shape) == 1 else features  # 确保二维

        new_features.extend(features.cpu().numpy())
        new_labels.extend(label.cpu().numpy())
        new_paths.extend(path)

    new_features = torch.tensor(new_features, dtype=torch.float32)
    new_labels = torch.tensor(new_labels, dtype=torch.long)
    

    if previous_library is not None:

        ref_features = []
        ref_labels = []
        
        for c in range(n_classes):
            class_prototypes = previous_library.prototype_library[c]
            valid_mask = ~torch.all(class_prototypes == 0, dim=1)
            valid_prototypes = class_prototypes[valid_mask]
            ref_features.extend(valid_prototypes.cpu().numpy())
            ref_labels.extend([c] * len(valid_prototypes))
        
        ref_features = torch.tensor(ref_features, dtype=torch.float32)

        aligned_features = feature_alignment(new_features, ref_features)
        

        library.update(
            new_features=aligned_features,
            new_labels=new_labels,
            new_paths=new_paths,
            threshold=args.update_threshold,
            strategy=args.update_strategy
        )
    else:

        library.update(
            new_features=new_features,
            new_labels=new_labels,
            new_paths=new_paths,
            threshold=args.update_threshold,
            strategy=args.update_strategy
        )
    

    os.makedirs(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold)), exist_ok=True)

    library.save(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold),f"prototype_library_epoch_{epoch}.pt"))

    
    print(f"Epoch {epoch}  prototype_library updated, number of prototypes: {library.current_id}, "
          f"version_weight: {args.version_weight}")
    
    return library

def FeaturePrototypeLibrary_update_multi_version(epoch, library, model, loader, n_classes, args, fold,previous_libraries=None):

    model.eval()
    

    new_features = []
    new_labels = []
    new_paths = []

    val_bar = tqdm(loader, desc='Feature Extraction for Prototype Update')
    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c, path) in enumerate(val_bar):

        data_WSI = data_WSI.cuda()
        data_omic1 = data_omic1.float().cuda()
        data_omic2 = data_omic2.float().cuda()
        data_omic3 = data_omic3.float().cuda()
        data_omic4 = data_omic4.float().cuda()
        data_omic5 = data_omic5.float().cuda()
        data_omic6 = data_omic6.float().cuda()
        label = label.long().cuda()
        c = c.float().cuda()
        data_omic = torch.cat([data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6], dim=0)
        data_omic = data_omic.unsqueeze(0)
        data_WSI = data_WSI.unsqueeze(0)
        with torch.no_grad():

            features = model.extract_features(x_path=data_WSI, x_omic=data_omic, phase='val', label=label, c=c)
            
            features = features.unsqueeze(0) if len(features.shape) == 1 else features  # 确保二维

        new_features.extend(features.cpu().numpy())
        new_labels.extend(label.cpu().numpy())
        new_paths.extend(path)

    new_features = torch.tensor(new_features, dtype=torch.float32)
    new_labels = torch.tensor(new_labels, dtype=torch.long)
    

    library.update(
        new_features=new_features,
        new_labels=new_labels,
        new_paths=new_paths,
        threshold=args.update_threshold,
        strategy=args.update_strategy
    )
    

    if previous_libraries and len(previous_libraries) > 0:

        current_prototypes = library.get_all_prototypes()
        
        for prev_library in previous_libraries:
            prev_prototypes = prev_library.get_all_prototypes()
            

            similarity_matrix = cosine_similarity(
                current_prototypes.cpu().numpy(),
                prev_prototypes.cpu().numpy()
            )
            

            for i in range(len(current_prototypes)):
                max_sim_idx = np.argmax(similarity_matrix[i])
                max_sim = similarity_matrix[i][max_sim_idx]
                

                if max_sim > args.version_similarity_threshold:

                    prev_proto = prev_prototypes[max_sim_idx]
                    

                    alpha = args.version_weight 
                    current_proto = current_prototypes[i]
                    fused_proto = (1 - alpha) * current_proto + alpha * prev_proto
                    

                    library.update_single_prototype(i, fused_proto)

    os.makedirs(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold)), exist_ok=True)

    library.save(os.path.join(args.prototype_dir, 'CCL',args.dataset,"fold_"+str(fold),f"prototype_library_epoch_{epoch}.pt"))
    

    
    print(f"Epoch {epoch}  muilti_vision prototype_library updated, number of prototypes: {library.current_id}, "
          f"version_weight: {args.version_weight}, version_similarity_threshold: {args.version_similarity_threshold}")
    
    return library


def feature_alignment(new_features, ref_features):
    """
    feature alignment function: align new features to reference feature space
    """
    # calculate reference feature mean and standard deviation
    ref_mean = ref_features.mean(dim=0, keepdim=True)
    ref_std = ref_features.std(dim=0, keepdim=True)
    
    # calculate new feature mean and standard deviation
    new_mean = new_features.mean(dim=0, keepdim=True)
    new_std = new_features.std(dim=0, keepdim=True)
    
    # normalize new features
    normalized_features = (new_features - new_mean) / (new_std + 1e-8)
    
    # align new features to reference features
    aligned_features = normalized_features * ref_std + ref_mean
    
    return aligned_features