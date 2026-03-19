from src.models.modules.resnet_custom import ResNet, BasicBlock
from src.models.modules.resnet_complex import ResNetComplex, BasicBlockComplex
from src.models.modules.siamese_resnet import SiameseResnetXY

import torch.nn as nn

from complexPyTorch.complexFunctions import complex_relu
from src.models.modules.complex_functions import CplxAdaptiveModReLU, CplxBatchNorm2d
from complexPyTorch.complexLayers import ComplexBatchNorm2d

def get_model(cfg): # 
    if cfg.name == 'resnetXY_complex' : # complex version
        # Load actiation function and normalization layer based on config
        activation_fun = cfg.get('activation_fun','complex_relu')
        if activation_fun == 'complex_relu':
            act_fun = complex_relu
        else:
            raise ValueError(f"Activation function {activation_fun} not implemented")
        norm_layer_type = cfg.get('norm_layer_type', 'complex_bn')
        if norm_layer_type == 'complex_bn':
            norm_layer = ComplexBatchNorm2d
        else: 
            raise ValueError(f"Cplx norm layer {norm_layer_type} not implemented")
        # Initialize model
        model = ResNetComplex(
            block=BasicBlockComplex,
            layers=cfg.layers, 
            blocks_sizes=[64, 128, 256, 512], 
            num_classes=1,
            inchannels=1, 
            norm_layer=norm_layer, 
            act_fun=act_fun
            )
    elif cfg.name =='resnetXY':
        inchannels = 2 if cfg.data_type == 'int_and_phase' else 1
        model = ResNet(BasicBlock, nn.Conv2d, layers=cfg.layers, blocks_sizes=[64, 128, 256, 512], large_init_conv=True, inchannels=inchannels, num_classes=1)
    if cfg.name == 'siamese_resnetXY':
        model = SiameseResnetXY(cfg, num_classes=1)
    else: 
        raise ValueError(f"Model name {cfg.name} not recognized. Available models: resnetXY_complex, resnetXY, siamese_resnetXY")
    return model