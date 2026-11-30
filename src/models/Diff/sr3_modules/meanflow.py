"""Conditional Pixel MeanFlow with dual-scale proxy conditioning.

The main image head predicts the average-velocity image field; the auxiliary
head provides the instantaneous velocity used during training. Based on
Yiyang Lu's pMF-main implementation (pmf.py and models/pmfDiT.py), under the
MIT License. See THIRD_PARTY_LICENSES.txt.
"""

import torch
from torch import nn
from torch.autograd import forward_ad


class PixelMeanFlow(nn.Module):
    is_meanflow = True

    def __init__(self, denoise_fn, image_size, channels=1, conditional=True,
                 P_mean=0.8, P_std=0.8, noise_scale=1.0,
                 data_proportion=0.5, norm_p=1.0, norm_eps=0.01,
                 t_eps=0.05):
        super().__init__()
        if not conditional:
            raise ValueError('This stage requires two proxy conditions.')
        if not 0 <= data_proportion <= 1 or not 0 < t_eps <= 1:
            raise ValueError('Invalid pMF data_proportion or t_eps.')
        if P_std < 0 or noise_scale <= 0 or norm_p < 0 or norm_eps <= 0:
            raise ValueError('Invalid pMF sampling/loss parameters.')
        self.denoise_fn = denoise_fn
        self.image_size = image_size
        self.channels = channels
        self.conditional = conditional
        self.P_mean, self.P_std = P_mean, P_std
        self.noise_scale = noise_scale
        self.data_proportion = data_proportion
        self.norm_p, self.norm_eps = norm_p, norm_eps
        self.t_eps = t_eps
        self.register_buffer('_pmf_version', torch.tensor(1, dtype=torch.int64))

    def set_loss(self, device):
        """Loss computation is defined directly in p_losses."""

    def set_new_noise_schedule(self, schedule_opt, device):
        """No-op: Pixel MeanFlow does not use a discrete noise schedule."""

    def sample_tr(self, x):
        b = x.shape[0]
        pair = torch.sigmoid(torch.randn(2, b, 1, 1, 1,
                                        device=x.device, dtype=x.dtype)
                             * self.P_std + self.P_mean)
        t, r = pair.unbind(0)
        # Assign the configured fraction of samples to the r=t flow-matching boundary.
        fm_mask = torch.arange(b, device=x.device) < int(b * self.data_proportion)
        r = torch.where(fm_mask.view(b, 1, 1, 1), t, r)
        return torch.maximum(t, r), torch.minimum(t, r)

    def u_fn(self, z, t, r, condition, return_aux=False):
        """x-prediction -> velocity; condition is constant under the JVP."""
        outputs = self.denoise_fn(torch.cat([condition, z], dim=1),
                                  (t - r).reshape(z.shape[0]),
                                  return_aux=return_aux)
        denom = t.clamp(min=self.t_eps, max=1.0)
        if return_aux:
            x_u, x_v = outputs
            return (z - x_u) / denom, (z - x_v) / denom
        return (z - outputs) / denom

    def meanflow_terms(self, z, t, r, condition):
        # h=0 gives the conditional instantaneous velocity used as JVP tangent.
        # It is a prediction, NOT the sample-wise target epsilon - HR.
        with torch.no_grad():
            _, v_c = self.u_fn(z, t, t, condition, return_aux=True)
        # The derivative is stop-gradient in pMF. Compute it without retaining
        # a parameter-gradient graph (much smaller memory at 256x256). Fork the
        # RNG so the following differentiable primal pass replays exactly the
        # same dropout masks. Forward AD stays active inside torch.no_grad().
        devices = [z.device.index] if z.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            with forward_ad.dual_level():
                z_dual = forward_ad.make_dual(z, v_c.detach())
                t_dual = forward_ad.make_dual(t, torch.ones_like(t))
                r_dual = forward_ad.make_dual(r, torch.zeros_like(r))
                u_dual = self.u_fn(z_dual, t_dual, r_dual, condition)
                du_dt = forward_ad.unpack_dual(u_dual).tangent.detach()
        u, v = self.u_fn(z, t, r, condition, return_aux=True)
        return u, du_dt, v

    def p_losses(self, x_in, noise=None):
        x = x_in['HR']
        condition = x_in['LR']
        t, r = self.sample_tr(x)
        # Optional noise is standard normal; apply the same scale as sampling.
        e = (torch.randn_like(x) if noise is None else noise) * self.noise_scale
        z = (1 - t) * x + t * e
        target = ((z - x) / t.clamp(min=self.t_eps, max=1.0)).detach()
        u, du_dt, v = self.meanflow_terms(z, t, r, condition)
        V = u + (t - r) * du_dt

        def adaptive_loss(error):
            squared = error.square().flatten(1).sum(1)
            return squared / (squared + self.norm_eps).pow(self.norm_p).detach()

        # Per-example losses allow correct batch reduction with DataParallel.
        return adaptive_loss(V - target) + adaptive_loss(v - target)

    @torch.no_grad()
    def super_resolution(self, x_in, continous=False):
        """Exactly one U-Net evaluation: z_1 -> z_0 = z_1 - u(z_1,1,0,c)."""
        b, _, h, w = x_in.shape
        z = torch.randn(b, self.channels, h, w, device=x_in.device,
                        dtype=x_in.dtype) * self.noise_scale
        # At t=1,r=0 the MeanFlow update is exactly the x-prediction itself.
        # Do not evaluate the auxiliary head or any JVP during inference.
        image = self.denoise_fn(torch.cat([x_in, z], dim=1),
                                torch.ones(b, device=z.device, dtype=z.dtype))
        if continous:
            # Stack the first proxy and reconstructed images along the batch axis.
            return torch.cat([x_in[:, :self.channels], image], dim=0)
        return image

    @torch.no_grad()
    def sample(self, batch_size=1, continous=False):
        raise ValueError('Conditional pMF sampling requires LR; use super_resolution(LR).')

    def forward(self, x, *args, **kwargs):
        return self.p_losses(x, *args, **kwargs)
