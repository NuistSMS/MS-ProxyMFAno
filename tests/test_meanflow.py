"""Numerical and integration tests for conditional Pixel MeanFlow.

Run from the project root:
    python -m unittest discover -s tests -p test_meanflow.py -v
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.models.Diff import create_model
from src.models.Diff.model import ProxyMF
from src.models.Diff.sr3_modules.meanflow import PixelMeanFlow
from src.models.Diff.sr3_modules.unet import UNet
from src.datasets.datasets_diff import SR3Dataset


def tiny_model(dropout=0.0):
    return PixelMeanFlow(UNet(
        in_channel=3, out_channel=1, inner_channel=8, norm_groups=4,
        channel_mults=(1, 2), attn_res=(8,), res_blocks=1,
        dropout=dropout, image_size=16, meanflow=True), image_size=16)


def wrapper_options(checkpoint_dir, phase='train'):
    path = Path(__file__).resolve().parents[1] / 'configs/sr_sr3_16_256.json'
    opt = json.loads('\n'.join(line.split('//')[0] for line in path.read_text().splitlines()))
    opt.update(phase=phase, gpu_ids=None, distributed=False)
    opt['path'].update(checkpoint=str(checkpoint_dir), resume_state=None)
    opt['model']['unet'].update(inner_channel=8, norm_groups=4,
                                channel_multiplier=[1, 2], attn_res=[8],
                                res_blocks=1, dropout=0.0)
    opt['model']['diffusion']['image_size'] = 16
    return opt


class AffineImages(nn.Module):
    """Analytic image field with distinct main/aux heads and both conditions."""
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))
        self.b = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
        self.av = nn.Parameter(torch.tensor(-0.1, dtype=torch.float64))

    def forward(self, inputs, h, return_aux=False):
        c1, c2, z = inputs.split(1, dim=1)
        h = h[:, None, None, None]
        x_u = self.a * z + self.b * h + 0.4 * c1 - 0.2 * c2
        x_v = self.av * z - 0.15 * h + 0.1 * c1 + 0.3 * c2
        return (x_u, x_v) if return_aux else x_u


class MeanFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        # Use one CPU thread for reproducible numerical comparisons.
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(41)

    def test_logit_normal_and_fm_boundary(self):
        model = tiny_model()
        for batch in (1, 2, 7, 8):
            t, r = model.sample_tr(torch.empty(batch, 1, 16, 16))
            self.assertTrue(torch.all((0 < r) & (r <= t) & (t < 1)))
            self.assertEqual(int((t == r).sum()), int(batch * 0.5))

    def test_analytic_jvp_and_loss_gradients(self):
        # Covers t<0.05, r=t, r=0 and a general interval. r stays fixed in JVP.
        net = AffineImages()
        model = PixelMeanFlow(net, 4, noise_scale=1.7).double()
        x = torch.randn(4, 1, 4, 4, dtype=torch.float64)
        c = torch.randn(4, 2, 4, 4, dtype=torch.float64)
        noise = torch.randn_like(x)
        t = torch.tensor([0.02, 0.3, 0.7, 0.9], dtype=x.dtype).view(-1, 1, 1, 1)
        r = torch.tensor([0.01, 0.3, 0.0, 0.2], dtype=x.dtype).view(-1, 1, 1, 1)
        z = (1 - t) * x + t * noise * 1.7
        d = t.clamp(0.05, 1)
        x_u = net.a * z + net.b * (t - r) + 0.4 * c[:, :1] - 0.2 * c[:, 1:]
        x_v0 = net.av * z + 0.1 * c[:, :1] + 0.3 * c[:, 1:]
        tangent = ((z - x_v0) / d).detach()
        expected_jvp = ((1 - net.a) * tangent - net.b) / d
        expected_jvp = expected_jvp - (z - x_u) / d.square() * (t > 0.05)
        u, jvp, v = model.meanflow_terms(z, t, r, c)
        torch.testing.assert_close(jvp, expected_jvp.detach())
        torch.testing.assert_close(u, (z - x_u) / d)
        self.assertFalse(jvp.requires_grad)
        self.assertTrue(u.requires_grad and v.requires_grad)
        # Independent reference formula, including detached adaptive weighting.
        x_v = x_v0 - 0.15 * (t - r)
        target = ((z - x) / d).detach()
        ref_V = (z - x_u) / d + (t - r) * expected_jvp.detach()
        ref_v = (z - x_v) / d
        def weight(err):
            sq = err.square().flatten(1).sum(1)
            return sq / (sq + 0.01).detach()
        expected_loss = (weight(ref_V - target) + weight(ref_v - target)).mean()
        model.sample_tr = lambda _: (t, r)
        actual_loss = model({'HR': x, 'LR': c}, noise=noise).mean()
        torch.testing.assert_close(actual_loss, expected_loss)
        expected_grad = torch.autograd.grad(expected_loss, tuple(net.parameters()))
        actual_grad = torch.autograd.grad(actual_loss, tuple(net.parameters()))
        for actual, expected in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, expected)

    def test_real_unet_jvp_matches_central_difference(self):
        model = tiny_model().double().eval()
        z = torch.randn(2, 1, 16, 16, dtype=torch.float64)
        c = torch.randn(2, 2, 16, 16, dtype=torch.float64)
        t = torch.full((2, 1, 1, 1), 0.7, dtype=z.dtype)
        r = torch.full_like(t, 0.2)
        _, jvp, _ = model.meanflow_terms(z, t, r, c)
        with torch.no_grad():
            _, tangent = model.u_fn(z, t, t, c, return_aux=True)
            delta = 1e-5
            positive = model.u_fn(z + delta * tangent, t + delta, r, c)
            negative = model.u_fn(z - delta * tangent, t - delta, r, c)
        torch.testing.assert_close(jvp, (positive - negative) / (2 * delta),
                                   atol=2e-6, rtol=2e-5)

    def test_dropout_training_updates_backbone_and_both_heads(self):
        model = tiny_model(dropout=0.2).train()
        data = {'LR': torch.randn(2, 2, 16, 16), 'HR': torch.randn(2, 1, 16, 16)}
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        for _ in range(2):
            optimizer.zero_grad()
            loss = model(data).mean()
            self.assertTrue(loss.isfinite())
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(parameter.grad.isfinite().all(), name)
            optimizer.step()
        for key in ('denoise_fn.downs.0.weight', 'denoise_fn.final_conv.block.3.weight',
                    'denoise_fn.final_conv_v.block.3.weight', 'denoise_fn.noise_level_mlp.1.weight'):
            self.assertFalse(torch.equal(before[key], dict(model.named_parameters())[key]))

    def test_jvp_replays_identical_dropout_for_primal(self):
        model = tiny_model(dropout=0.2).train()
        c = torch.randn(2, 2, 16, 16)
        z = torch.randn(2, 1, 16, 16)
        t = torch.full((2, 1, 1, 1), 0.7)
        r = torch.full_like(t, 0.2)
        predictions = []
        def capture(_module, _inputs, outputs):
            primary = outputs[0] if isinstance(outputs, tuple) else outputs
            predictions.append(torch.autograd.forward_ad.unpack_dual(primary).primal.detach().clone())
        handle = model.denoise_fn.register_forward_hook(capture)
        model.meanflow_terms(z, t, r, c)
        handle.remove()
        self.assertEqual(len(predictions), 3)
        torch.testing.assert_close(predictions[1], predictions[2], atol=0, rtol=0)

    def test_unchanged_rap_pairing_keeps_normal_hr(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for scale in ('scale1', 'scale2'):
                for name, value in (('NORMAL', 30), ('NORMAL_CNV', 80), ('NORMAL_DME', 130)):
                    folder = root / scale / name
                    folder.mkdir(parents=True)
                    Image.fromarray(np.full((16, 16), value, dtype=np.uint8)).save(folder / 'pair.png')
            (root / 'HR').mkdir()
            Image.fromarray(np.full((16, 16), 200, dtype=np.uint8)).save(root / 'HR/pair.png')
            data = SR3Dataset('val', str(root / 'scale1/NORMAL'),
                              str(root / 'scale2/NORMAL'), str(root / 'HR'), resize=16)
            # Normalize paths to exercise all three RAP selection branches
            # on Windows and POSIX systems.
            data.file_list = [Path(p).as_posix() for p in data.file_list]
            data.lr2_map = {k: Path(p).as_posix() for k, p in data.lr2_map.items()}
            for draw, value in ((0.1, 80), (0.5, 130), (0.9, 30)):
                with patch('src.datasets.datasets_diff.np.random.rand', return_value=draw):
                    sample = data[0]
                torch.testing.assert_close(sample['LR'], torch.full((2, 16, 16), value / 127.5 - 1))
                torch.testing.assert_close(sample['HR'], torch.full((1, 16, 16), 200 / 127.5 - 1))

    def test_sampling_is_one_nfe_and_exact_x_prediction(self):
        model = tiny_model().eval()
        for batch in (1, 3):
            c = torch.randn(batch, 2, 16, 16)
            calls, aux_calls = [], []
            hook = model.denoise_fn.register_forward_hook(lambda *args: calls.append(1))
            aux_hook = model.denoise_fn.final_conv_v.register_forward_hook(lambda *args: aux_calls.append(1))
            torch.manual_seed(9)
            actual = model.super_resolution(c)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(aux_calls), 0)
            hook.remove()
            aux_hook.remove()
            torch.manual_seed(9)
            z = torch.randn(batch, 1, 16, 16)
            t = torch.ones(batch, 1, 1, 1)
            expected = z - model.u_fn(z, t, torch.zeros_like(t), c)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual.shape, (batch, 1, 16, 16))
            torch.manual_seed(9)
            process = model.super_resolution(c, True)
            torch.testing.assert_close(process[:batch], c[:, :1])
            torch.testing.assert_close(process[batch:], actual)

    def test_both_proxy_channels_affect_sampling(self):
        model = tiny_model().eval()
        c = torch.randn(1, 2, 16, 16)
        torch.manual_seed(4)
        baseline = model.super_resolution(c)
        for channel in (0, 1):
            changed = c.clone()
            changed[:, channel] += 0.5
            torch.manual_seed(4)
            self.assertFalse(torch.allclose(model.super_resolution(changed), baseline))

    def test_checkpoint_resume_and_legacy_schedule_api(self):
        with tempfile.TemporaryDirectory() as temp:
            opt = wrapper_options(temp)
            model = create_model(opt)
            data = {'LR': torch.randn(2, 2, 16, 16), 'HR': torch.randn(2, 1, 16, 16)}
            model.feed_data(data)
            model.optimize_parameters()
            model.save_network(epoch=2, iter_step=5)
            resumed_opt = copy.deepcopy(opt)
            resumed_opt['model']['which_model_G'] = 'pmf'
            resumed_opt['path']['resume_state'] = str(Path(temp) / 'I5_E2')
            resumed = create_model(resumed_opt)
            self.assertEqual((resumed.begin_epoch, resumed.begin_step), (2, 5))
            for key, value in model.netG.state_dict().items():
                torch.testing.assert_close(value, resumed.netG.state_dict()[key])
            resumed.feed_data(data)
            for target in (model, resumed):
                torch.manual_seed(7)
                target.optimize_parameters()
            for original, restored in zip(model.netG.parameters(), resumed.netG.parameters()):
                torch.testing.assert_close(original, restored)
            # Schedules remain a no-op, even if a caller still supplies 2000 steps.
            resumed.test(continuous=False)
            self.assertEqual(resumed.get_current_visuals()['SR'].shape, (2, 1, 16, 16))
            torch.manual_seed(3)
            before = resumed.netG.eval().super_resolution(data['LR'])
            resumed.set_new_noise_schedule({'n_timestep': 2000}, schedule_phase='val')
            torch.manual_seed(3)
            after = resumed.netG.eval().super_resolution(data['LR'])
            torch.testing.assert_close(before, after)
            self.assertFalse(hasattr(resumed.netG, 'betas'))

    def test_legacy_config_aliases_and_checkpoint_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            opt = wrapper_options(temp, phase='val')
            condition = torch.randn(2, 2, 16, 16)
            baseline = None
            for alias in ('proxymf', 'pmf', 'sr3'):
                with self.subTest(alias=alias):
                    opt['model']['which_model_G'] = alias
                    torch.manual_seed(41)
                    model = create_model(opt)
                    self.assertIsInstance(model, ProxyMF)
                    self.assertIsInstance(model.netG, PixelMeanFlow)
                    torch.manual_seed(7)
                    prediction = model.netG.eval().super_resolution(condition)
                    if baseline is None:
                        baseline = prediction
                    else:
                        torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
            state = model.netG.state_dict()
            del state['_pmf_version']
            torch.save(state, Path(temp) / 'old_gen.pth')
            opt['path']['resume_state'] = str(Path(temp) / 'old')
            with self.assertRaisesRegex(ValueError, 'SR3 checkpoint cannot resume pMF'):
                create_model(opt)


if __name__ == '__main__':
    unittest.main()
