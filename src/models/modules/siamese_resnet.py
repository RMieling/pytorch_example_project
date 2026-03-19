from src.models.modules.resnet_custom import ResNet, BasicBlock
import torch
from torch import Tensor
import torch.nn as nn


class SiameseResnetXY(nn.Module):

    def __init__(
        self,
        cfg,
        num_classes=1,
        return_features=False,
    ) -> None:
        super(SiameseResnetXY, self).__init__()
        self.cfg = cfg
        self.return_features = return_features

        assert cfg.data_type == 'int_and_phase',("Siamese model only makes sense if both int_and_phase is loaded via data.cfg.data_type")

        self.concat_channel_size = cfg.get('concat_channel_size',256)
        # siamese models
        self.net1 = ResNet(BasicBlock, nn.Conv2d, layers=cfg.layers, blocks_sizes=[64, 128, 256, 512], large_init_conv=True, inchannels=1, num_classes=self.concat_channel_size)
        self.net2 = ResNet(BasicBlock, nn.Conv2d, layers=cfg.layers, blocks_sizes=[64, 128, 256, 512], large_init_conv=True, inchannels=1, num_classes=self.concat_channel_size)
        # additional classifier
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(2*self.concat_channel_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        # assert x.shape[1] == 2("Channel dimension must be 2")
        x1 = self.net1(x[:,0:1,:,...])  # process int and phase separately
        x2 = self.net2(x[:,1:2,:,...])
        x = torch.cat((x1,x2),axis=1)
        x = self.relu(x)
        x = self.fc(x)
        if self.return_features:
            return x, (x1, x2)
        else:
            return x



if __name__=='__main__':
    from omegaconf import OmegaConf

    x = torch.rand((4,2,224,244))
    cfg = {}
    cfg['data_type'] = 'int_and_phase'
    cfg['layers']=[2,2,2,2]
    cfg = OmegaConf.create(cfg)
    net = SiameseResnetXY(cfg)
    y = net(x)
    print(f'Finished processing, prediction output shape {y.shape}')