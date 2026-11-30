import os
import torch
import torch.nn as nn


class BaseModel():
    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device(
            'cuda' if opt['gpu_ids'] is not None else 'cpu')
        self.begin_step = 0
        self.begin_epoch = 0

    def feed_data(self, data):
        pass

    def optimize_parameters(self):
        pass

    def get_current_visuals(self):
        pass

    def get_current_losses(self):
        pass

    def print_network(self):
        pass

    def set_device(self, x):
        if isinstance(x, dict):
            return {
                key: self.set_device(item) if item is not None else None
                for key, item in x.items()
            }

        elif isinstance(x, list):
            return [
                self.set_device(item) if item is not None else None
                for item in x
            ]

        elif isinstance(x, tuple):
            return tuple(
                self.set_device(item) if item is not None else None
                for item in x
            )

        elif hasattr(x, "to"):
            return x.to(self.device)

        else:
            return x


    def get_network_description(self, network):
        '''Get the string and total parameters of the network'''
        if isinstance(network, nn.DataParallel):
            network = network.module
        s = str(network)
        n = sum(map(lambda x: x.numel(), network.parameters()))
        return s, n
