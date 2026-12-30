"""Train one generator against its own discriminator.

    python train.py --model gated_loop --seed 1

Writes log.csv, sample grids and checkpoint.pt to outputs/<model>_seed<seed>/.
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from data import load_mnist
from models import GENERATORS, LATENT_DIM, Discriminator, expected_passes, make_generator

# Frozen after the pilot (seed 0). Full runs use new seeds: 1, 2 and 3.
STEPS = 10_000
EXIT_COST = 0.001
EMA_DECAY = 0.999

LOG_FIELDS = ["step", "d_loss", "g_loss", "score_real", "score_fake", "avg_passes", "seconds"]


def real_batches(images, batch_size, rng):
    """Yield shuffled batches forever, reshuffling after each pass over the data."""
    while True:
        order = torch.randperm(len(images), generator=rng)
        for i in range(0, len(images) - batch_size + 1, batch_size):
            yield images[order[i : i + batch_size].to(images.device)]


@torch.no_grad()
def update_average(average, generator, step):
    """Move the averaged weights a little towards the current ones (faster during the first steps)."""
    decay = min(EMA_DECAY, (1 + step) / (10 + step))
    for avg_param, param in zip(average.parameters(), generator.parameters()):
        avg_param.lerp_(param, 1 - decay)


def save_samples(generator, z, path):
    with torch.no_grad():
        images, _ = generator(z)
    images = F.interpolate(images, scale_factor=4, mode="nearest")
    save_image(images, path, nrow=8, normalize=True, value_range=(-1, 1))


def train(
    model,
    seed=0,
    steps=STEPS,
    exit_cost=EXIT_COST,
    batch_size=128,
    lr=2e-4,
    log_every=100,
    save_every=1000,
    out_root="outputs",
    device=None,
    images=None,
):
    """Train and return (averaged generator, discriminator, log rows).

    The averaged generator is a running average of the generator's weights. It takes no part in
    training, but gives steadier results, so samples and scores use it. exit_cost only affects
    gated_loop.
    """
    config = dict(model=model, seed=seed, steps=steps, exit_cost=exit_cost, batch_size=batch_size, lr=lr)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if images is None:
        images, _ = load_mnist(train=True, device=device)

    # Reseeding before each network gives every model the same starting discriminator.
    torch.manual_seed(seed)
    generator = make_generator(model).to(device)
    average = copy.deepcopy(generator).requires_grad_(False)
    torch.manual_seed(seed)
    discriminator = Discriminator().to(device)

    # Separate random streams give every model the same real images and noise in the same order.
    batches = real_batches(images, batch_size, torch.Generator().manual_seed(seed))
    noise_rng = torch.Generator().manual_seed(seed + 1_000_000)

    def noise(n):
        return torch.randn(n, LATENT_DIM, generator=noise_rng).to(device)

    g_opt = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.0, 0.9))
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.0, 0.9))

    out_dir = Path(out_root) / f"{model}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_z = noise(64)
    log = []
    start = time.time()

    with open(out_dir / "log.csv", "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, LOG_FIELDS)
        writer.writeheader()

        for step in range(1, steps + 1):
            # Discriminator step: hinge loss, pushing real scores above 1 and fake scores below -1.
            real = next(batches)
            with torch.no_grad():
                fake, _ = generator(noise(batch_size))
            score_real, score_fake = discriminator(real), discriminator(fake)
            d_loss = F.relu(1 - score_real).mean() + F.relu(1 + score_fake).mean()
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()

            # Generator step. Freezing the discriminator skips gradients it would not use.
            discriminator.requires_grad_(False)
            fake, exit_probs = generator(noise(batch_size))
            g_loss = -discriminator(fake).mean()
            total_loss = g_loss
            if exit_probs is not None:
                avg_passes = expected_passes(exit_probs).mean()
                total_loss = g_loss + exit_cost * avg_passes
            g_opt.zero_grad()
            total_loss.backward()
            g_opt.step()
            discriminator.requires_grad_(True)
            update_average(average, generator, step)

            if step % log_every == 0 or step == steps:
                row = {
                    "step": step,
                    "d_loss": d_loss.item(),
                    "g_loss": g_loss.item(),
                    "score_real": score_real.mean().item(),
                    "score_fake": score_fake.mean().item(),
                    "avg_passes": "" if exit_probs is None else avg_passes.item(),
                    "seconds": round(time.time() - start, 1),
                }
                if not torch.isfinite(d_loss + g_loss):
                    raise RuntimeError(f"{model} seed {seed}: loss is not finite at step {step}")
                log.append(row)
                writer.writerow(row)
                log_file.flush()

            if step % save_every == 0 or step == steps:
                save_samples(average, fixed_z, out_dir / f"samples_{step:06d}.png")
                torch.save(
                    {
                        "config": config,
                        "step": step,
                        "generator": generator.state_dict(),
                        "generator_average": average.state_dict(),
                        "discriminator": discriminator.state_dict(),
                    },
                    out_dir / "checkpoint.pt",
                )
                passes = "" if exit_probs is None else f", avg passes {avg_passes.item():.2f}"
                print(
                    f"{model} seed {seed} step {step}/{steps}: d_loss {d_loss.item():.3f}, "
                    f"g_loss {g_loss.item():.3f}{passes}, {time.time() - start:.0f}s",
                    flush=True,
                )

    return average, discriminator, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one GAN.")
    parser.add_argument("--model", required=True, choices=list(GENERATORS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--exit-cost", type=float, default=EXIT_COST, help="cost per expected pass (gated_loop only)")
    parser.add_argument("--threads", type=int, help="CPU threads to use (default: PyTorch's choice)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    train(args.model, seed=args.seed, steps=args.steps, exit_cost=args.exit_cost)
