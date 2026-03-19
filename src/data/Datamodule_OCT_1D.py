from torch.utils.data import DataLoader
from lightning import LightningDataModule
import src.data.OCT_1D_dataset as OCT_1D_dataset
from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt


class OCT_datamodule(LightningDataModule):

    def __init__(self, cfg):
        super(OCT_datamodule, self).__init__()
        self.cfg = cfg
        # load data paths and indices

        self.imgpath = {}
        self.csvpath_train = cfg.path.OCT.train[0] # [fold]
        self.csvpath_val = cfg.path.OCT.val[0] # [fold]
        self.csvpath_test = cfg.path.OCT.test
        self.csv = {}
        states = ['train','val','test']

        self.csv['train'] = pd.read_csv(self.csvpath_train)
        self.csv['val'] = pd.read_csv(self.csvpath_val)
        self.csv['test'] = pd.read_csv(self.csvpath_test)

        for state in states:
            self.csv[state]['settype'] = state # train, test or val
            self.csv[state]['setname'] = 'OCT' # custom field for dataset name
            # self.csv[state]['img_path'] = cfg.path.pathBase + self.csv[state]['img_path']  # path to h5py file!

    def setup(self, stage: Optional[str] = None):
        # called on every GPU
        if stage == "test":
            if not hasattr(self,'test'):
                self.test = OCT_1D_dataset.DataSet(self.csv['test'],self.cfg)
        else:
            if not hasattr(self,'train'):
                self.train = OCT_1D_dataset.DataSet(self.csv['train'],self.cfg) 
                self.val= OCT_1D_dataset.DataSet(self.csv['val'],self.cfg)
                

    def train_dataloader(self):
        return DataLoader(
            self.train, 
            batch_size=self.cfg.batch_size, 
            num_workers=self.cfg.num_workers, 
            persistent_workers=self.cfg.get('persistent_workers',True), 
            pin_memory=self.cfg.get('pin_memory',True), 
            shuffle=True, 
            drop_last=self.cfg.get('droplast',False)
            )

    def val_dataloader(self):
        return DataLoader(
            self.val, 
            batch_size=self.cfg.batch_size, 
            num_workers=self.cfg.num_workers, 
            persistent_workers=self.cfg.get('persistent_workers',True), 
            pin_memory=self.cfg.get('pin_memory',True), 
            shuffle=False
            )


    def test_dataloader(self):
        return DataLoader(
            self.test, 
            batch_size=self.cfg.batch_size, 
            num_workers=self.cfg.num_workers, 
            persistent_workers=self.cfg.get('persistent_workers',True), 
            pin_memory=self.cfg.get('pin_memory',True), 
            shuffle=False
            )


    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """
        pass
