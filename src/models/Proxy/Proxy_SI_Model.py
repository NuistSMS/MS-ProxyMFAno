from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost, decay, epsilon=1e-5):
        super(VectorQuantizerEMA, self).__init__()

        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings

        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        nn.init.xavier_uniform_(self._embedding.weight)  
        self._commitment_cost = commitment_cost

        self.register_buffer('_ema_cluster_size', torch.zeros(num_embeddings))
        self._ema_w = nn.Parameter(torch.Tensor(num_embeddings, self._embedding_dim))
        self._ema_w.data.normal_()

        self._decay = decay
        self._epsilon = epsilon

    def forward(self, inputs):
        # Convert inputs from BCHW -> BHWC
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape

        # Flatten input
        flat_input = inputs.view(-1, self._embedding_dim)

        # Calculate distances
        distances = (torch.sum(flat_input ** 2, dim=1, keepdim=True)
                     + torch.sum(self._embedding.weight ** 2, dim=1)
                     - 2 * torch.matmul(flat_input, self._embedding.weight.t()))

        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # Quantize and unflatten
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)

        # Use EMA to update the embedding vectors
        if self.training:
            self._ema_cluster_size = self._ema_cluster_size * self._decay + \
                                     (1 - self._decay) * torch.sum(encodings, 0)

            # Laplace smoothing of the cluster size
            n = torch.sum(self._ema_cluster_size.data)
            self._ema_cluster_size = (
                    (self._ema_cluster_size + self._epsilon)
                    / (n + self._num_embeddings * self._epsilon) * n)

            dw = torch.matmul(encodings.t(), flat_input)
            self._ema_w = nn.Parameter(self._ema_w * self._decay + (1 - self._decay) * dw)

            self._embedding.weight = nn.Parameter(self._ema_w / self._ema_cluster_size.unsqueeze(1))

        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self._commitment_cost * e_latent_loss

        # Straight Through Estimator
        quantized = inputs + (quantized - inputs).detach()
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        # Convert quantized from BHWC -> BCHW
        return loss, quantized.permute(0, 3, 1, 2).contiguous(), perplexity, encodings


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Encoder_conv(nn.Module):
    def __init__(self):
        super(Encoder_conv, self).__init__()
        conv_start = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)

        self.down_scale = nn.Sequential(
            conv_start,
            DoubleConv(32, 64),
            Down(64, 128),
            Down(128, 256),
            Down(256, 512),
            Down(512, 1024),
        )

    def forward(self, x):
        return self.down_scale(x)


class Up(nn.Module):
    """Upscaling with Up Sampling then double conv"""

    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()
        self.up_scale = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            DoubleConv(out_channels, out_channels)
        )

    def forward(self, x):
        return self.up_scale(x)


class Decoder_conv(nn.Module):
    def __init__(self):
        super(Decoder_conv, self).__init__()
        #conv_end = nn.Conv2d(in_channels=64,out_channels=1, kernel_size=3,padding=1)

        conv_end = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=3, padding=1),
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


class Model_conv(nn.Module):
    def __init__(self, commitment_cost, num_embeddings=128, embedding_dim=64, decay=0.99):
        super(Model_conv, self).__init__()
        self.encoder = Encoder_conv()
        self.pre_vq_conv = nn.Conv2d(in_channels=1024,
                                     out_channels=embedding_dim,
                                     kernel_size=1,
                                     stride=1)
        self.pre_vq_bn = nn.BatchNorm2d(embedding_dim)  # 添加归一化层
        self.vq_vae = VectorQuantizerEMA(num_embeddings, embedding_dim,
                                         commitment_cost, decay)
        self.aft_vq_conv = nn.Conv2d(in_channels=64,
                                     out_channels=1024,
                                     kernel_size=1,
                                     stride=1)
        self.decoder = Decoder_conv()


        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        z = self.encoder(x)
        z = self.pre_vq_conv(z)
        z = self.pre_vq_bn(z)  
        loss, quantized, perplexity, _ = self.vq_vae(z)
        quantized = self.aft_vq_conv(quantized)
        x_recon = self.decoder(quantized) 
        return loss, x_recon, perplexity

if __name__ == "__main__":
    input = torch.randn(2,1,256,256)
    model = Model_conv(commitment_cost=0.25)
    loss, x_recon, perplexity = model(input)
    print(f"output_loss:{loss}")
    print(f"output_x_recon:{x_recon.size()}")
    print(f"output_perplexity:{perplexity}")