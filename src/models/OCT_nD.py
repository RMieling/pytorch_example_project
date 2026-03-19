import torch
import numpy as np
import pickle
import os
from torch import nn
from lightning import LightningModule
from torchmetrics import R2Score, MeanAbsoluteError, MeanSquaredError, MeanAbsolutePercentageError, ExplainedVariance, MetricCollection

from timm.optim import create_optimizer_v2
from timm.scheduler.cosine_lr import CosineLRScheduler
from src.models.modules.get_model import get_model

from src.utils.utils import plot_sample_wandb

from collections import OrderedDict

class OCT_nD(LightningModule): 
    '''Lightning Class for the OCT Force Estimation tasks with different nD models'''
    def __init__(self,cfg,prefix=''):
        super().__init__()
       
        self.lr = cfg.lr
        self.bs = cfg.batch_size

        # Model
        self.model = get_model(cfg)
        
        # Loss function for the regression task
        self.criterion = nn.MSELoss() 

        # learning rate scheduler, not used if None
        self.LRSched = cfg.get('LR_Scheduler',None)
        
        # Optimizer
        self.optim = cfg.optim
        
        # convenient for n-Fold CV
        self.prefix = prefix

        self.cfg = cfg

        self.save_hyperparameters()

        self.validation_step_outputs = []
        self.test_step_outputs = []

    def forward(self, x):
        x = self.model(x)
        return x

    def training_step(self, batch):

        x = batch['inputs'] # get the input
        y = batch['labels'] # get the target

        pred = self(x)
        
        loss = self.criterion(pred,y)

        # log train metrics: calling self.log will automatically aggregate metrics across all GPUs and nodes and save them to the specified loggers
        self.log(f'{self.prefix}train/loss', loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True) 
        
        return {"loss": loss, "preds": pred.detach(), "targets": y}

    def validation_step(self, batch, batch_idx) :

        x = batch['inputs'] # get the input
        y = batch['labels'] # get the target

        pred = self(x)
        
        loss = self.criterion(pred,y)

        self.log(f'{self.prefix}val/loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        outputs = {'loss': loss, 'preds': pred.detach(), 'targets': y, 'dataset_idx': batch['dataset_idx'], 'elem_idx': batch['elem_idx']}

        self.validation_step_outputs.append(outputs)

        return outputs

    def on_validation_epoch_end(self) -> None:

        preds = torch.cat([x['preds'] for x in self.validation_step_outputs]) # aggregate predictions
        targets = torch.cat([x['targets'] for x in self.validation_step_outputs]) # aggregate targets
        dataset_indices = torch.cat([x['dataset_idx'] for x in self.validation_step_outputs]) # aggregate indices

        # calculate metrics for the validation set 
        metric_collection = MetricCollection([ 
                            MeanAbsoluteError(),
                            MeanSquaredError(),
                            ExplainedVariance(),
                            MeanAbsolutePercentageError(),
                            R2Score()
                            ]).to(torch.device(self.device))
        
        # separate the different measuements
        preds_all, targets_all = [], []
        for dset in torch.unique(dataset_indices):
            targets_traj = targets[dataset_indices==dset] 
            preds_traj = preds[dataset_indices==dset] 
            relative_forces = self.trainer.datamodule.cfg.relative_forces
            if relative_forces:
                assert self.trainer.datamodule.cfg.get('limit_samples','sample_per_sequence') == 'sample_per_sequence', "Cumsum for relative forces must be adapted if not sampled once per sequence"
                targets_traj = torch.cumsum(targets_traj,dim=0) # / config['sample_length']
                preds_traj = torch.cumsum(preds_traj,dim=0) # / config['sample_length']     
            preds_all.append(preds_traj)
            targets_all.append(targets_traj)

        # calcuate metrics for logging
        metrics = metric_collection(torch.cat(preds_all), torch.cat(targets_all))
        
        for i,metric in enumerate(metrics):
            self.log(f'{self.prefix}val/{metric}', metrics[metric], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
            # self.log(f'{self.prefix}val/{metric_collection.names[i]}', metric, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        metric_collection.reset()

        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx) :

        x = batch['inputs'] # get the input
        y = batch['labels'] # get the target

        pred = self(x)
        
        loss = self.criterion(pred,y)

        self.log(f'{self.prefix}test/loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        outputs = {'loss': loss, 'preds': pred, 'targets': y, 'dataset_idx': batch['dataset_idx'], 'elem_idx': batch['elem_idx']}

        self.test_step_outputs.append(outputs)

        return outputs
 

    def on_test_epoch_end(self) -> None:

        preds = torch.cat([x['preds'] for x in self.test_step_outputs]) # aggregate predictions
        targets = torch.cat([x['targets'] for x in self.test_step_outputs]) # aggregate targets
        dataset_indices = torch.cat([x['dataset_idx'] for x in self.test_step_outputs]) # aggregate indices

        metric_collection = MetricCollection([ 
                            MeanAbsoluteError(),
                            MeanSquaredError(),
                            ExplainedVariance(),
                            MeanAbsolutePercentageError(),
                            R2Score()
                            ]).to(torch.device(self.device))
        
        # separate the different measuements
        preds_all, targets_all = [], []
        dict_per_traj = {}
        for dset in torch.unique(dataset_indices):
            dset_idx = dset.item()
            dict_per_traj[dset_idx] = {}
            targets_traj = targets[dataset_indices==dset].cpu().detach().numpy()
            preds_traj = preds[dataset_indices==dset].cpu().detach().numpy()
            relative_forces = self.trainer.datamodule.cfg.relative_forces
            if relative_forces:
                assert self.trainer.datamodule.cfg.get('limit_samples','sample_per_sequence') == 'sample_per_sequence', "Cumsum for relative forces must be adapted if not sampled once per sequence"
                targets_traj = np.cumsum(targets_traj) # / config['sample_length']
                preds_traj = np.cumsum(preds_traj) # / config['sample_length']
            dict_per_traj[dset_idx]['preds_traj'] = preds_traj
            dict_per_traj[dset_idx]['targets_traj'] = targets_traj
            # move back to gpu
            preds_traj = torch.from_numpy(preds_traj).to(torch.device(self.device))
            targets_traj = torch.from_numpy(targets_traj).to(torch.device(self.device))          
            preds_all.append(preds_traj)
            targets_all.append(targets_traj)
            # calculate metrices      
            metrics = metric_collection(preds_traj,targets_traj)
            metric_collection.reset()
            for key in metrics:
                metrics[key] = metrics[key].cpu().item()
            dict_per_traj[dset_idx]['metrics'] = metrics
            dict_per_traj[dset_idx]['length'] = len(dict_per_traj[dset_idx]['targets_traj'])
        mae_traj = np.array([dict_per_traj[dict]['metrics']["MeanAbsoluteError"] for dict in dict_per_traj])
        sort_index = np.argsort(mae_traj)
        best_idx, worst_idx = sort_index[0], sort_index[-1]

        # calcuate metrics for logging
        metrics = metric_collection(torch.cat(preds_all), torch.cat(targets_all))
        for i,metric in enumerate(metrics):
            self.log(f'{self.prefix}test/{metric}', metrics[metric], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
            # self.log(f'{self.prefix}test/{metric_collection.names[i]}', metric, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        metric_collection.reset()
        

        if self.cfg.get('pickle_preds',False):
            # get list of filenames from trajectories in test set
            test_files = list(self.trainer.datamodule.csv['test']['file_path'])
            dict_per_traj['test_files'] = test_files
            dict_per_traj['mae_traj'] = mae_traj
            dict_per_traj['mae_sort_idx'] = sort_index
            with open(os.path.join(self.trainer.log_dir,f'{self.prefix[:-1]}_preds_dict.pkl'),'wb') as f:
                pickle.dump(dict_per_traj,f)  

        if self.cfg.get('plot_individual_samples',False): 
            debug = True if self.logger is None else False
            plot_sample_wandb(self.logger,
                predictions=dict_per_traj[best_idx]['preds_traj'], 
                labels=dict_per_traj[best_idx]['targets_traj'], 
                plot_name='test_best_sample',
                debug=debug
            )
            plot_sample_wandb(self.logger,
                predictions=dict_per_traj[worst_idx]['preds_traj'], 
                labels=dict_per_traj[worst_idx]['targets_traj'], 
                plot_name='test_worst_sample',
                debug=debug
            )       

        self.test_step_outputs.clear()

    def configure_optimizers(self):
        # Optimizer:
        return_dict = {}
        return_dict['optimizer'] = create_optimizer_v2(model_or_params = self, # pass the model 
                                    opt = self.optim, # pass here the optimizer name (e.g. 'Adam', 'SGD', etc.) see timm.optim for more options
                                    lr = self.lr, # pass here the learning rate
                                    weight_decay = self.cfg.get('weight_decay',0), # pass here the weight decay
                                    layer_decay = self.cfg.get('layer_decay',None) # pass here the layer decay
                                    )
        # LR Schedule
        if self.LRSched is not None: 
            if self.LRSched=='plateau' :
                return_dict['lr_scheduler'] = { 'scheduler' : torch.optim.lr_scheduler.ReduceLROnPlateau(return_dict['optimizer'], mode='min', factor=self.cfg.get('factor_LRsched', 0.3), patience=self.cfg.get('patience_LRsched', 10) ),
                                                'monitor': f'{self.prefix}val/loss' }

            if self.LRSched == 'step':
                return_dict['lr_scheduler'] = { 'scheduler' : torch.optim.lr_scheduler.StepLR(return_dict['optimizer'], self.cfg.get('gamma_LRsched', 0.3), self.cfg.get('step_size',25), verbose=True)}

            if self.LRSched == 'CosineRestart':
                return_dict['lr_scheduler'] = { 'scheduler' : CosineLRScheduler(optimizer = return_dict['optimizer'],
                                                                                t_initial = self.cfg.get('t_initial',3),
                                                                                lr_min = self.lr,
                                                                                cycle_decay = self.cfg.get('cycle_decay',.5),
                                                                                cycle_limit = self.cfg.get('cycle_limit',2),
                                                                                warmup_t = self.cfg.get('warmup_epochs',2),
                                                                                warmup_lr_init = self.lr * 0.01
                                                                                )}
                                                                            
        return return_dict

    def update_prefix(self, prefix):
        self.prefix = prefix 



