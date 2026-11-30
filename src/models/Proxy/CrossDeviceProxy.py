from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


# =========================================================
# AdaIN 工具函数
# =========================================================

def calc_mean_std(feat, eps=1e-5):
    """
    feat: [N, C, H, W]
    return:
        mean: [N, C, 1, 1]
        std:  [N, C, 1, 1]
    """
    mean = feat.mean(dim=(2, 3), keepdim=True)
    var = feat.var(dim=(2, 3), keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    return mean, std


def adain_to_A(feat, A_mean, A_std, strength=0.5, eps=1e-5):
    """
    把当前输入 feat 的通道统计对齐到 A 平台统计。

    feat:   [N, C, H, W]
    A_mean: [C] 或 [1, C, 1, 1]
    A_std:  [C] 或 [1, C, 1, 1]

    strength:
        0.0: 不做 AdaIN
        1.0: 完全对齐到 A 统计
        0.3/0.5: 推荐起点
    """
    feat_mean, feat_std = calc_mean_std(feat, eps)

    if A_mean.dim() == 1:
        A_mean = A_mean.view(1, -1, 1, 1)

    if A_std.dim() == 1:
        A_std = A_std.view(1, -1, 1, 1)

    A_mean = A_mean.to(feat.device)
    A_std = A_std.to(feat.device)

    normalized = (feat - feat_mean) / feat_std
    aligned = normalized * A_std + A_mean

    out = (1.0 - strength) * feat + strength * aligned
    return out


# =========================================================
# VQ-VAE EMA 码本模块
# =========================================================

class VectorQuantizerEMA(nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        commitment_cost,
        decay,
        epsilon=1e-5
    ):
        super(VectorQuantizerEMA, self).__init__()

        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings

        # 真正的码本 codebook
        # 保存 key: vq_vae._embedding.weight
        self._embedding = nn.Embedding(
            self._num_embeddings,
            self._embedding_dim
        )
        nn.init.xavier_uniform_(self._embedding.weight)

        self._commitment_cost = commitment_cost
        self._decay = decay
        self._epsilon = epsilon

        # EMA cluster size，保存进 state_dict
        self.register_buffer(
            "_ema_cluster_size",
            torch.zeros(num_embeddings)
        )

        # EMA 累积码本向量，作为 buffer 更合适，不参与 optimizer 更新
        self.register_buffer(
            "_ema_w",
            torch.randn(num_embeddings, self._embedding_dim)
        )

    def forward(self, inputs):
        """
        inputs: [B, C, H, W]
        """

        # BCHW -> BHWC
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape

        # Flatten: [B*H*W, C]
        flat_input = inputs.view(-1, self._embedding_dim)

        # 计算到每个 code vector 的距离
        distances = (
            torch.sum(flat_input ** 2, dim=1, keepdim=True)
            + torch.sum(self._embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(flat_input, self._embedding.weight.t())
        )

        # 最近邻码本索引
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)

        # one-hot encodings: [B*H*W, num_embeddings]
        encodings = torch.zeros(
            encoding_indices.shape[0],
            self._num_embeddings,
            device=inputs.device
        )
        encodings.scatter_(1, encoding_indices, 1)

        # 查表量化
        quantized = torch.matmul(
            encodings,
            self._embedding.weight
        ).view(input_shape)

        # EMA 更新码本，只在训练阶段更新
        if self.training:
            with torch.no_grad():
                # 更新 cluster size
                cluster_size = torch.sum(encodings, dim=0)

                self._ema_cluster_size.mul_(self._decay).add_(
                    cluster_size,
                    alpha=1.0 - self._decay
                )

                # Laplace smoothing
                n = torch.sum(self._ema_cluster_size)

                smoothed_cluster_size = (
                    (self._ema_cluster_size + self._epsilon)
                    / (n + self._num_embeddings * self._epsilon)
                    * n
                )

                # 更新 ema_w
                dw = torch.matmul(encodings.t(), flat_input)

                self._ema_w.mul_(self._decay).add_(
                    dw,
                    alpha=1.0 - self._decay
                )

                # 更新实际码本
                self._embedding.weight.data.copy_(
                    self._ema_w / smoothed_cluster_size.unsqueeze(1)
                )

        # commitment loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self._commitment_cost * e_latent_loss

        # Straight-through estimator
        quantized = inputs + (quantized - inputs).detach()

        # perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(
            -torch.sum(avg_probs * torch.log(avg_probs + 1e-10))
        )

        # BHWC -> BCHW
        quantized = quantized.permute(0, 3, 1, 2).contiguous()

        return loss, quantized, perplexity, encodings, encoding_indices


# =========================================================
# UNet-like Encoder / Decoder
# =========================================================

class DoubleConv(nn.Module):
    """
    (Conv2d => BN => ReLU) * 2
    """

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()

        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                mid_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                mid_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    MaxPool2d + DoubleConv
    """

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()

        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Encoder_conv(nn.Module):
    def __init__(self):
        super(Encoder_conv, self).__init__()

        conv_start = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.down_scale = nn.Sequential(
            conv_start,          # 输出: 32
            DoubleConv(32, 64),  # 输出: 64
            Down(64, 128),       # 输出: 128
            Down(128, 256),      # 输出: 256
            Down(256, 512),      # 输出: 512
            Down(512, 1024),     # 输出: 1024
        )

    def forward(self, x):
        return self.down_scale(x)


class Up(nn.Module):
    """
    ConvTranspose2d + DoubleConv
    """

    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()

        self.up_scale = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=2,
                stride=2
            ),
            DoubleConv(out_channels, out_channels)
        )

    def forward(self, x):
        return self.up_scale(x)


class Decoder_conv(nn.Module):
    def __init__(self):
        super(Decoder_conv, self).__init__()

        conv_end = nn.Sequential(
            nn.Conv2d(
                in_channels=64,
                out_channels=1,
                kernel_size=3,
                padding=1
            ),
            nn.Sigmoid()
        )

        self.up_scale = nn.Sequential(
            Up(1024, 512),
            Up(512, 256),
            Up(256, 128),
            Up(128, 64),
            conv_end,
        )

    def forward(self, x):
        return self.up_scale(x)


# =========================================================
# 最终模型：码本 + A统计量 + encoder/decoder权重 都在一个模型里
# =========================================================
class Model_conv(nn.Module):
    def __init__(
        self,
        commitment_cost,
        num_embeddings=128,
        embedding_dim=64,
        decay=0.99,
        use_adain=False,
        adain_strength=0.5,
    ):
        super(Model_conv, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay

        # 是否启用 AdaIN
        # 注意：普通 Python 属性不会进入 state_dict
        self.use_adain = use_adain
        self.adain_strength = adain_strength

        # Encoder
        self.encoder = Encoder_conv()

        # 1024 -> embedding_dim
        self.pre_vq_conv = nn.Conv2d(
            in_channels=1024,
            out_channels=embedding_dim,
            kernel_size=1,
            stride=1
        )

        self.pre_vq_bn = nn.BatchNorm2d(embedding_dim)

        # VQ codebook
        self.vq_vae = VectorQuantizerEMA(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            commitment_cost=commitment_cost,
            decay=decay
        )

        # embedding_dim -> 1024
        self.aft_vq_conv = nn.Conv2d(
            in_channels=embedding_dim,
            out_channels=1024,
            kernel_size=1,
            stride=1
        )

        # Decoder
        self.decoder = Decoder_conv()

        # =================================================
        # A 平台 AdaIN 统计量，作为 buffer 保存进 state_dict
        # =================================================

        # A_pre_vq_mean: [embedding_dim]
        self.register_buffer(
            "A_pre_vq_mean",
            torch.zeros(embedding_dim)
        )

        # A_pre_vq_std: [embedding_dim]
        self.register_buffer(
            "A_pre_vq_std",
            torch.ones(embedding_dim)
        )

        # 是否已经写入真实 A 统计量
        self.register_buffer(
            "has_A_adain_stats",
            torch.tensor(False)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )
                if m.bias is not None:
                    init.constant_(m.bias, 0)

            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

            elif isinstance(m, nn.Linear):
                init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    @torch.no_grad()
    def set_A_adain_stats(self, mean, std):
        """
        把 A 平台统计出来的 pre_vq latent mean/std 写入模型 buffer。

        mean: [embedding_dim]
        std:  [embedding_dim]
        """
        mean = mean.detach().to(self.A_pre_vq_mean.device)
        std = std.detach().to(self.A_pre_vq_std.device)

        if mean.shape != self.A_pre_vq_mean.shape:
            raise ValueError(
                f"mean shape mismatch: got {mean.shape}, "
                f"expected {self.A_pre_vq_mean.shape}"
            )

        if std.shape != self.A_pre_vq_std.shape:
            raise ValueError(
                f"std shape mismatch: got {std.shape}, "
                f"expected {self.A_pre_vq_std.shape}"
            )

        self.A_pre_vq_mean.copy_(mean)
        self.A_pre_vq_std.copy_(std.clamp_min(1e-8))

        self.has_A_adain_stats.copy_(
            torch.tensor(
                True,
                device=self.has_A_adain_stats.device
            )
        )

    def encode_pre_vq(self, x):
        """
        得到进入 VQ 前的 latent z。

        z shape:
            [B, embedding_dim, H/16, W/16]
        例如输入 256x256 时：
            [B, 64, 16, 16]
        """
        z = self.encoder(x)
        z = self.pre_vq_conv(z)
        z = self.pre_vq_bn(z)
        return z

    def forward(self, x, return_indices=False):
        """
        x: [B, 1, H, W]
        """

        # Encoder + pre-vq projection
        z = self.encode_pre_vq(x)

        # AdaIN 对齐到 A 平台 latent 统计
        if self.use_adain:
            if not bool(self.has_A_adain_stats.item()):
                raise RuntimeError(
                    "use_adain=True, but A AdaIN stats have not been set. "
                    "Please call model.set_A_adain_stats(A_mean, A_std) first, "
                    "or load a state_dict that already contains A_pre_vq_mean/std."
                )

            z = adain_to_A(
                feat=z,
                A_mean=self.A_pre_vq_mean,
                A_std=self.A_pre_vq_std,
                strength=self.adain_strength
            )

        # VQ quantization
        loss, quantized, perplexity, encodings, encoding_indices = self.vq_vae(z)

        # Decoder
        quantized = self.aft_vq_conv(quantized)
        x_recon = self.decoder(quantized)

        if return_indices:
            return loss, x_recon, perplexity, encodings, encoding_indices

        return loss, x_recon, perplexity


# =========================================================
# 统计 A 平台 pre_vq latent 的 mean/std
# =========================================================

@torch.no_grad()
def collect_A_pre_vq_stats(model, dataloader, device, eps=1e-8):
    """
    Collect channel-wise mean/std of pre-VQ latent features on A-platform data.

    统计位置：
        image -> encoder -> pre_vq_conv -> pre_vq_bn

    注意：
        - model 必须处于 eval 逻辑下统计 BN running stats。
        - use_adain 必须关闭。
        - dataloader 可以返回 dict / tuple / tensor。
    """

    model.eval()

    # 统计 A 平台 latent 时，不能启用 AdaIN
    if hasattr(model, "use_adain"):
        old_use_adain = model.use_adain
        model.use_adain = False
    else:
        old_use_adain = None

    sum_ = None
    sum_sq = None
    count = 0

    for data in dataloader:
        # =================================================
        # 兼容 Dataset 返回格式
        # =================================================
        if isinstance(data, dict):
            # 你的 OCTDataset 返回的是 dict
            x = data["image"]
        elif isinstance(data, (list, tuple)):
            # 如果是 TensorDataset / 自定义 tuple dataset
            x = data[0]
        else:
            # 如果 dataloader 直接返回 tensor
            x = data

        x = x.to(device, non_blocking=True)

        # =================================================
        # 取 pre-VQ latent
        # 这里应该包含：
        # encoder -> pre_vq_conv -> pre_vq_bn
        # =================================================
        z = model.encode_pre_vq(x)  # [B, C, H, W]

        # AMP 下也建议转 float32 统计，防止数值误差
        z = z.float()

        # channel-wise sum
        batch_sum = z.sum(dim=(0, 2, 3))
        batch_sum_sq = (z ** 2).sum(dim=(0, 2, 3))
        batch_count = z.shape[0] * z.shape[2] * z.shape[3]

        if sum_ is None:
            sum_ = batch_sum
            sum_sq = batch_sum_sq
        else:
            sum_ += batch_sum
            sum_sq += batch_sum_sq

        count += batch_count

    if count == 0:
        raise RuntimeError("collect_A_pre_vq_stats: dataloader is empty.")

    mean = sum_ / count
    var = sum_sq / count - mean ** 2
    var = var.clamp_min(eps)
    std = torch.sqrt(var)

    # 恢复原来的 use_adain 状态
    if old_use_adain is not None:
        model.use_adain = old_use_adain

    return mean.detach(), std.detach()



# =========================================================
# 保存 checkpoint：一个 .pt 里包含所有内容
# =========================================================

def save_model_checkpoint(
    model,
    path,
    commitment_cost=0.25,
    num_embeddings=128,
    embedding_dim=64,
    decay=0.99,
    use_adain=True,
    adain_strength=0.5,
):
    """
    保存一个 checkpoint。

    里面包含：
        1. encoder 权重
        2. decoder 权重
        3. pre_vq_conv / pre_vq_bn 权重
        4. VQ 码本 vq_vae._embedding.weight
        5. VQ EMA 状态 _ema_cluster_size / _ema_w
        6. A_pre_vq_mean / A_pre_vq_std
        7. 模型配置 config
    """
    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": {
            "commitment_cost": commitment_cost,
            "num_embeddings": num_embeddings,
            "embedding_dim": embedding_dim,
            "decay": decay,
            "use_adain": use_adain,
            "adain_strength": adain_strength,
        }
    }

    torch.save(ckpt, path)


def load_model_checkpoint(path, device):
    """
    从 checkpoint 加载模型。
    """
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]

    model = Model_conv(
        commitment_cost=cfg["commitment_cost"],
        num_embeddings=cfg["num_embeddings"],
        embedding_dim=cfg["embedding_dim"],
        decay=cfg["decay"],
        use_adain=cfg["use_adain"],
        adain_strength=cfg["adain_strength"],
    )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, cfg



# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.randn(2, 1, 256, 256).to(device)

    model = Model_conv(
        commitment_cost=0.25,
        num_embeddings=128,
        embedding_dim=64,
        decay=0.99,
        use_adain=False,
        adain_strength=0.5,
    ).to(device)

    model.eval()

    with torch.no_grad():
        loss, x_recon, perplexity = model(input_tensor)

    print(f"output_loss: {loss}")
    print(f"output_x_recon: {x_recon.size()}")
    print(f"output_perplexity: {perplexity}")

    print("\n===== state_dict keys related to codebook and A stats =====")
    state = model.state_dict()

    for k in state.keys():
        if "vq_vae" in k or "A_pre_vq" in k or "has_A" in k:
            print(k, state[k].shape if hasattr(state[k], "shape") else state[k])
