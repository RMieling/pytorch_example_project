from torch.utils.data import Dataset
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import h5py
import itertools
import time
from scipy.signal import butter, sosfiltfilt
import random
import os

"""
Implementation of the Dataset class for training, validation and test data
"""

class DataSet(Dataset): 
   
    def __init__(self, csv, cfg):
        super(DataSet, self).__init__()
        # Load filenames from pd dataframe
        self.filenames = csv['file_name'].to_list()
        self.filenames =[os.path.join(cfg.data_dir,file) for file in self.filenames] 
        self.cfg = cfg
        self.csv = csv
        self.set = csv['settype'].values[0]
        self.preload = cfg.get('preload', False)

        self.sequence_length = cfg.sequence_length
        self.relative_forces = cfg.relative_forces
        self.filter_forces = cfg.get('filter_forces',False)
        self.aug_temporal_flip = cfg.get('aug_temporal_flip', False)

        self.limit_samples = cfg.get('limit_samples','sample_per_sequence')

        # define h5 datasets to load from
        # self.dataset_names = self.cfg.dataset_name  # ['octInt', 'octPhase']
        datasets_int = [h5py.File(file, 'r')['octInt'] for file in self.filenames]
        datasets_phase = [h5py.File(file, 'r')['octPhase'] for file in self.filenames]

        # determine dataset sizes from one
        # Get indices to file and element
        self.trajectory_sizes = [dset.shape[0] for dset in datasets_int]  # reduce for sequence
        self.trajectory_sizes = [(size - self.sequence_length)//self.cfg.get('t_downsample_data', 1) for size in self.trajectory_sizes]
        self.dset_indices = list(np.repeat(list(range(len(self.filenames))), self.trajectory_sizes))
        self.indices = list(itertools.chain.from_iterable([range(size) for size in self.trajectory_sizes]))
        self.indices = [index*self.cfg.get('t_downsample_data', 1) for index in self.indices]
        
        if self.limit_samples == 'sample_per_sequence':
            self.indices = self.indices[::self.sequence_length]
            self.dset_indices = self.dset_indices[::self.sequence_length]

        # Get labels 
        # self.labelset_name = self.cfg.labelset_name 
        self.labelset_name = 'forceLabel'
        labelsets = [h5py.File(file, 'r')[self.labelset_name] for file in self.filenames]
        self.label_data = {}
        
        # always preload labels for filtering
        print(f'Loading force lables with filter forces = {self.filter_forces} (default values)')
        for p, label_set in enumerate(labelsets):
            labels = label_set[:]
            if self.filter_forces:
                labels = self.filt_targets(labels)
            self.label_data[p] = labels
            # Make data read only so that it is not changed during getitem!
            self.label_data[p].flags.writeable = False

        # Preload
        if self.preload:
            start_time_preload = time.time()
            self.input_data_int = {}
            self.input_data_phase = {}
            print(f'Pre-Loading Data ')
            for p, (dset_int,dset_phase) in enumerate(zip(datasets_int,datasets_phase)):
                self.input_data_int[p] = dset_int[:] 
                input_data_phase = dset_phase[:]
                self.input_data_phase[p] = input_data_phase
                # Make data read only so that it is not changed during getitem!
                self.input_data_int[p].flags.writeable = False
                self.input_data_phase[p].flags.writeable = False
                if p % 5 == 0:
                    print("Datasets Loaded:", p, "/", len(datasets_int), '- Preload Duration: ',
                          time.time() - start_time_preload, end="\r")
                    
        self.length = len(self.indices)
        print('Length of Set', self.set, self.length)

    def filt_targets(self, data, cutoff=10, fs=91e3, order=3, padlen = 1000):
        """
        Butter filter with sampling frequency Hz, order of filter and cutoff frequency Hz
        order = 3
        fs = 91e3     # sample rate OCT in Hz
        cutoff = 10  # default
        padlen = 1000 # default padding
        """
        data = np.squeeze(data)
        self.sos = butter(order, cutoff, fs=fs, btype='low', analog=False, output='sos')
        y = sosfiltfilt(self.sos, data, padlen=padlen)
        y = np.expand_dims(y,axis=1)
        return y

    def __len__(self):
        return self.length

    def normalize_input(self, data):
        if self.cfg.get('zero_one_normalize_real', False):
            min_vol = np.min(data)
            max_vol = np.max(data)
            data = (data - min_vol) / (max_vol - min_vol)
        return data
      
    def __getitem__(self, idx):
        samples = {}
        data, label, dset_idx, elem_idx = self.load_data(idx)
        samples['inputs'] = data
        samples['labels'] = label
        samples['dataset_idx'] = dset_idx
        samples['elem_idx'] = elem_idx
        return samples
        
    def load_data(self, idx):
        dset_idx = self.dset_indices[idx]
        elem_idx = self.indices[idx]

        # vary selection of sequences during training with different starting elem_idx
        if self.set == 'train':
            elem_idx = elem_idx - np.random.randint(self.sequence_length,size=1)
            elem_idx = max(elem_idx.item(),0)

        if self.preload:
            data_int = self.input_data_int[dset_idx][elem_idx:elem_idx + self.sequence_length]
            data_phase = self.input_data_phase[dset_idx][elem_idx:elem_idx + self.sequence_length]
        else:
            dataset_int = h5py.File(self.filenames[dset_idx], 'r')['octInt']
            dataset_phase = h5py.File(self.filenames[dset_idx], 'r')['octPhase']
            data_int = dataset_int[elem_idx:elem_idx + self.sequence_length]
            data_phase = dataset_phase[elem_idx:elem_idx + self.sequence_length]

        # potentially normalize magnitude and assemble complex number
        data_int = self.normalize_input(data_int)
        # cast to float
        data_int = data_int.astype(np.float32)
        data_phase = data_phase.astype(np.float32)

        # Load data based on config settings for model type and data type
        if self.cfg.model_type == 'real':
            if self.cfg.data_type == 'only_int':
                data = data_int
                data = np.expand_dims(data, 0)
            elif self.cfg.data_type == 'only_phase':
                data = data_phase
                data = np.expand_dims(data, 0)
            elif self.cfg.data_type == 'int_and_phase':
                data = np.stack((data_int,data_phase),axis=0)
            else:
                raise ValueError("data_type in datamodule not implemented, Options are: 'only_int', 'only_phase', 'int_and_phase'")
        elif self.cfg.model_type == 'complex':
            if self.cfg.data_type == 'only_int':
                data = data_int * np.exp(1j *  np.zeros_like(data_int))
            elif self.cfg.data_type == 'only_phase':
                data = np.ones_like(data_phase) * np.exp(1j *  data_phase)
            elif self.cfg.data_type == 'int_and_phase':
                data = data_int * np.exp(1j *  data_phase)
            else:
                raise ValueError("data_type in datamodule not implemented, Options are: 'only_int', 'only_phase', 'int_and_phase'")
            # create channel dim
            data = np.expand_dims(data, 0)
        else:
            raise ValueError("model_type in model not implemented, Options are: 'real' and 'complex' ")

        labels = self.label_data[dset_idx][elem_idx:elem_idx + self.sequence_length]
        
        if self.relative_forces:
            label = labels[-1] - labels[0]
        else:
            label = labels[-1]

        # Apply data augmentation by random temporal flipping  during training
        if self.set == 'train':
            if self.aug_temporal_flip:
                do_flip = random.random() < 0.5
                if do_flip:
                    data = np.flip(data,axis=1).copy()
                    if self.relative_forces:
                        label = labels[0] - labels[-1]
                    else:
                        label = labels[0]

        label = label.astype(np.float32)

        return data, label, dset_idx, elem_idx


if __name__ == "__main__":

    import rootutils
    from torch.utils.data import DataLoader
    import os
    from omegaconf import OmegaConf
    
    root_dir = rootutils.setup_root(os.path.abspath(''), indicator=".project-root", pythonpath=True)

    cfg = OmegaConf.load(f'{root_dir}/configs/data/OCT_1D_base.yaml')
    cfg_spec = OmegaConf.load(f'{root_dir}/configs/data/OCT_1D_testSplit.yaml')

    cfg = OmegaConf.merge(cfg, cfg_spec)
    cfg = cfg.cfg

    cfg.preload = False

    cfg.data_type = 'int_and_phase'
    
    # cfg.ref_input = False
    cfg.sequence_length = 512
    cfg.model_type = 'real'

    df = pd.read_csv(f'{root_dir}/configs/data/splits/nestedCVALNew/outerFold0/test.csv')
    df['settype'] = 'test'

    df = df.drop([0,1])

    cfg.aug_temporal_flip = True
    cfg.relative_forces = True
    cfg.filter_forces = True
    test = DataSet(df,cfg)
  
    test_loader = DataLoader(
            test, 
            batch_size=32, # len(test)
            num_workers=0, 
            persistent_workers=False, 
            pin_memory=False, 
            shuffle=False
            )
    
    outputs = []
    for epoch in range(5):
        for i,batch in enumerate(test_loader):
            outputs.append(batch) # get the input
    y = np.concatenate([batch['labels'] for batch in outputs])
    fig = plt.figure()
    counts, bins = np.histogram(y,bins=50)
    plt.stairs(counts, bins)
    fig.savefig(f'{root_dir}/configs/logs/debug_plot.png')

    outputs = []
    for i,batch in enumerate(test_loader):
        outputs.append(batch) # get the input
    y = np.concatenate([batch['labels'] for batch in outputs])
    y = np.cumsum(y)

    cfg.relative_forces = False
    test_abs = DataSet(df,cfg)
    test_loader_abs = DataLoader(
            test_abs, 
            batch_size=32, 
            num_workers=0, 
            persistent_workers=False, 
            pin_memory=False, 
            shuffle=False
            )
    
    outputs = []
    for i,batch in enumerate(test_loader_abs):
        outputs.append(batch) # get the input
    y_abs = np.concatenate([batch['labels'] for batch in outputs])

    # # for batch_size = len(loader)
    # batch = next(iter(test_loader_abs))
    
    fig = plt.figure()
    plt.plot(y_abs,label='absolute')
    plt.plot(y,label='relative')
    plt.legend()
    fig.savefig(f'{root_dir}/configs/logs/debug_plot.png')
    plt.close()

