import logging
logger = logging.getLogger('base')


def create_model(opt):
    from .model import DDPM, ProxyMF
    M = DDPM if opt['model']['which_model_G'] == 'ddpm' else ProxyMF
    m = M(opt)
    logger.info('Model [{:s}] is created.'.format(m.__class__.__name__))
    return m
