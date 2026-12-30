"""Four generators that differ only in their body, and one discriminator design.

    regular        6 separate blocks, 16 channels
    regular_small  6 separate blocks, 8 channels 
    loop           1 block applied 6 times, 16 channels
    gated_loop     1 block applied up to 6 times, with a message gate and an exit gate
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

LATENT_DIM = 32
NUM_PASSES = 6
STEM_CHANNELS = 8


def group_norm(channels):
    return nn.GroupNorm(channels // 4, channels)  # 4 channels per group at every width


class Block(nn.Module):
    """The update F(h). The body adds it to the state h."""

    def __init__(self, channels):
        super().__init__()
        self.norm1 = group_norm(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = group_norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, h):
        h = self.conv1(F.silu(self.norm1(h)))
        return self.conv2(F.silu(self.norm2(h)))


class RegularBody(nn.Module):
    """Separate weights for every layer: h = h + F_i(h)."""

    def __init__(self, channels, num_passes=NUM_PASSES):
        super().__init__()
        self.blocks = nn.ModuleList(Block(channels) for _ in range(num_passes))

    def forward(self, h, early_exit=False):
        for block in self.blocks:
            h = h + block(h)
        return h, None


class LoopBody(nn.Module):
    """The same weights on every pass: h = h + F(h)."""

    def __init__(self, channels, num_passes=NUM_PASSES):
        super().__init__()
        self.block = Block(channels)
        self.num_passes = num_passes

    def forward(self, h, early_exit=False):
        for _ in range(self.num_passes):
            h = h + self.block(h)
        return h, None


class GatedLoopBody(nn.Module):
    """The same weights on every pass, with two gates.

    Message gate: how much of the update to accept, per channel and pixel.
    Exit gate: the chance of stopping after this pass, one value per image.
    """

    def __init__(self, channels, num_passes=NUM_PASSES):
        super().__init__()
        self.block = Block(channels)
        self.message_gate = nn.Conv2d(2 * channels, channels, 1)
        self.exit_gate = nn.Linear(channels, 1)
        nn.init.constant_(self.exit_gate.bias, -2.0)  # start out biased towards continuing
        self.num_passes = num_passes

    def step(self, h):
        update = self.block(h)
        gate = torch.sigmoid(self.message_gate(torch.cat([h, update], dim=1)))
        return h + gate * update

    def stop_chance(self, h):
        return torch.sigmoid(self.exit_gate(h.mean(dim=(2, 3)))).squeeze(1)

    def forward(self, h, early_exit=False):
        return self._run_early_exit(h) if early_exit else self._run_weighted(h)

    def _run_weighted(self, h):
        """Run every pass and average the states, weighted by the chance of exiting at each."""
        still_running = h.new_ones(h.shape[0])
        average = torch.zeros_like(h)
        exit_probs = []
        for i in range(self.num_passes):
            h = self.step(h)
            is_last = i == self.num_passes - 1
            # The last pass takes all the leftover probability.
            p = still_running if is_last else still_running * self.stop_chance(h)
            average = average + p.view(-1, 1, 1, 1) * h
            still_running = still_running - p
            exit_probs.append(p)
        return average, torch.stack(exit_probs, dim=1)

    def _run_early_exit(self, h):
        """Stop each image once its total exit probability reaches 0.5, and skip its later passes."""
        output = torch.zeros_like(h)
        exit_probs = h.new_zeros(h.shape[0], self.num_passes)
        active = torch.arange(h.shape[0], device=h.device)
        still_running = h.new_ones(h.shape[0])
        for i in range(self.num_passes):
            h = self.step(h)
            if i == self.num_passes - 1:
                stop = torch.ones_like(active, dtype=torch.bool)
            else:
                still_running = still_running * (1 - self.stop_chance(h))
                stop = still_running <= 0.5
            output[active[stop]] = h[stop]
            exit_probs[active[stop], i] = 1.0
            h, active, still_running = h[~stop], active[~stop], still_running[~stop]
            if len(active) == 0:
                break
        return output, exit_probs


class Generator(nn.Module):
    """Noise (N, 32) -> images (N, 1, 14, 14) in [-1, 1]. Only the body differs between models."""

    def __init__(self, body_class, channels):
        super().__init__()
        self.stem_linear = nn.Linear(LATENT_DIM, STEM_CHANNELS * 7 * 7)
        self.stem_conv = nn.Conv2d(STEM_CHANNELS, channels, 3, padding=1)
        self.body = body_class(channels)
        self.up_norm = group_norm(channels)
        self.up_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.out_norm = group_norm(channels)
        self.out_conv = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, z, early_exit=False):
        """Return (images, exit_probs).

        exit_probs has shape (N, passes) for the gated loop and is None for the others.
        early_exit only affects the gated loop, and is meant for evaluation: the choice of
        when to stop is a hard one, so the exit gate gets no gradient from it.
        """
        h = self.stem_conv(self.stem_linear(z).view(-1, STEM_CHANNELS, 7, 7))
        h, exit_probs = self.body(h, early_exit=early_exit)
        h = F.interpolate(F.silu(self.up_norm(h)), scale_factor=2, mode="nearest")
        h = self.up_conv(h)
        return torch.tanh(self.out_conv(F.silu(self.out_norm(h)))), exit_probs


class Discriminator(nn.Module):
    """Images (N, 1, 14, 14) -> one realness score each, shape (N,)."""

    def __init__(self):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(1, 16, 3, stride=2, padding=1))  # 14x14 -> 7x7
        self.conv2 = spectral_norm(nn.Conv2d(16, 32, 3, stride=2, padding=1))  # 7x7 -> 4x4
        self.linear = spectral_norm(nn.Linear(32 * 4 * 4, 1))

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.conv2(x), 0.2)
        return self.linear(x.flatten(1)).squeeze(1)


GENERATORS = {
    "regular": (RegularBody, 16),
    "regular_small": (RegularBody, 8),
    "loop": (LoopBody, 16),
    "gated_loop": (GatedLoopBody, 16),
}


def make_generator(name):
    return Generator(*GENERATORS[name])


def expected_passes(exit_probs):
    """Average number of passes per image, shape (N,)."""
    passes = torch.arange(1, exit_probs.shape[1] + 1, device=exit_probs.device)
    return (exit_probs * passes).sum(dim=1)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    for name in GENERATORS:
        generator = make_generator(name)
        print(f"{name:14} {count_params(generator):7,} total, {count_params(generator.body):7,} in the body")
    print(f"{'discriminator':14} {count_params(Discriminator()):7,} total")
