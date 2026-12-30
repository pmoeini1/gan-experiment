"""Score trained generators (their averaged weights) with one frozen MNIST classifier.

    python evaluate.py                              # every run in outputs/
    python evaluate.py outputs/loop_seed0           # chosen runs

Metrics (also saved to metrics.json in each run folder):
    distance   Fréchet distance to real test images on classifier features (lower is better)
    digits     how many of the 10 digits the generator makes: each needs at least 1% of
               samples classified as that digit with 90% confidence or more
    confident  share of samples classified with 90% confidence or more
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import load_mnist
from models import LATENT_DIM, expected_passes, make_generator

CLASSIFIER_PATH = Path("outputs/classifier.pt")
CLASSIFIER_TRAIN_SIZE = 50_000  # the other 10,000 training images stay unseen, as a real-image baseline
CONFIDENT = 0.9
MIN_DIGIT_SHARE = 0.01


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.hidden = nn.Linear(64 * 3 * 3, 64)
        self.out = nn.Linear(64, 10)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 14x14 -> 7x7
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 7x7 -> 3x3
        return F.relu(self.hidden(x.flatten(1)))

    def forward(self, x):
        return self.out(self.features(x))


def train_classifier(images, labels, epochs=3, batch_size=128, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    classifier = Classifier().to(images.device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(images), generator=rng).split(batch_size):
            batch = batch.to(images.device)
            loss = F.cross_entropy(classifier(images[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return classifier


def get_classifier(device="cpu", path=CLASSIFIER_PATH):
    """Load the frozen classifier, training it the first time.

    Distances are only comparable between runs scored with the same classifier file.
    """
    path = Path(path)
    if path.exists():
        classifier = Classifier().to(device)
        classifier.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    else:
        print(f"Training the classifier (saved to {path})")
        images, labels = load_mnist(train=True, device=device)
        classifier = train_classifier(images[:CLASSIFIER_TRAIN_SIZE], labels[:CLASSIFIER_TRAIN_SIZE])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(classifier.state_dict(), path)
    return classifier.eval().requires_grad_(False)


def frechet_distance(a, b):
    """Fréchet distance between Gaussians fitted to two feature sets of shape (N, D)."""
    a, b = a.double().cpu(), b.double().cpu()
    mean_a, mean_b, cov_a, cov_b = a.mean(0), b.mean(0), a.T.cov(), b.T.cov()
    # trace(sqrt(cov_a @ cov_b)), using only symmetric matrices for numerical stability
    values, vectors = torch.linalg.eigh(cov_a)
    root_a = vectors @ torch.diag(values.clamp(min=0).sqrt()) @ vectors.T
    trace_root = torch.linalg.eigvalsh(root_a @ cov_b @ root_a).clamp(min=0).sqrt().sum()
    distance = (mean_a - mean_b).square().sum() + cov_a.trace() + cov_b.trace() - 2 * trace_root
    return max(distance.item(), 0.0)


@torch.no_grad()
def score_images(images, classifier, real_features):
    features = torch.cat([classifier.features(batch) for batch in images.split(1000)])
    confidence, digit = classifier.out(features).softmax(dim=1).max(dim=1)
    is_confident = confidence >= CONFIDENT
    digit_shares = torch.bincount(digit[is_confident], minlength=10) / len(images)
    return {
        "distance": frechet_distance(features, real_features),
        "digits": int((digit_shares >= MIN_DIGIT_SHARE).sum()),
        "confident": is_confident.float().mean().item(),
        "digit_shares": [round(share, 4) for share in digit_shares.tolist()],
    }


@torch.no_grad()
def generate(generator, num_samples, early_exit=False, seed=12345):
    """Return (images, exit_probs or None). The noise is the same for every model."""
    device = next(generator.parameters()).device
    z = torch.randn(num_samples, LATENT_DIM, generator=torch.Generator().manual_seed(seed)).to(device)
    images, exit_probs = zip(*(generator(batch, early_exit=early_exit) for batch in z.split(1000)))
    return torch.cat(images), None if exit_probs[0] is None else torch.cat(exit_probs)


def evaluate_run(run_dir, classifier, real_features, num_samples=10_000):
    """Score one run. The gated loop is scored twice: as trained, and with a true early exit."""
    run_dir = Path(run_dir)
    device = next(classifier.parameters()).device
    checkpoint = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True)
    model = checkpoint["config"]["model"]
    generator = make_generator(model).to(device).eval()
    generator.load_state_dict(checkpoint["generator_average"])

    results = {"config": checkpoint["config"], "step": checkpoint["step"], "num_samples": num_samples}
    for mode in ["weighted", "early_exit"] if model == "gated_loop" else ["standard"]:
        images, exit_probs = generate(generator, num_samples, early_exit=mode == "early_exit")
        results[mode] = score_images(images, classifier, real_features)
        if exit_probs is not None:
            results[mode]["avg_passes"] = expected_passes(exit_probs).mean().item()
            results[mode]["exit_shares"] = [round(p, 4) for p in exit_probs.mean(dim=0).tolist()]
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def load_evaluator(device="cpu"):
    """Return the classifier and its features for the 10,000 real test images."""
    classifier = get_classifier(device)
    images, _ = load_mnist(train=False, device=device)
    with torch.no_grad():
        real_features = torch.cat([classifier.features(batch) for batch in images.split(1000)])
    return classifier, real_features


def print_row(name, scores):
    passes = f"{scores['avg_passes']:.2f}" if "avg_passes" in scores else ""
    print(f"{name:34} {scores['distance']:9.2f} {scores['digits']:7} {scores['confident']:10.1%} {passes:>7}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score trained generators.")
    parser.add_argument("runs", nargs="*", help="run folders (default: every run in outputs/)")
    parser.add_argument("--samples", type=int, default=10_000)
    args = parser.parse_args()
    runs = args.runs or sorted(path.parent for path in Path("outputs").glob("*/checkpoint.pt"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier, real_features = load_evaluator(device)
    test_images, test_labels = load_mnist(train=False, device=device)
    with torch.no_grad():
        accuracy = (classifier(test_images).argmax(dim=1) == test_labels).float().mean().item()
    print(f"Classifier test accuracy: {accuracy:.2%}\n")

    print(f"{'':34} {'distance':>9} {'digits':>7} {'confident':>10} {'passes':>7}")
    unseen_real = load_mnist(train=True, device=device)[0][CLASSIFIER_TRAIN_SIZE:]
    print_row("real images (best case)", score_images(unseen_real, classifier, real_features))
    for run in runs:
        results = evaluate_run(run, classifier, real_features, args.samples)
        for mode in ("standard", "weighted", "early_exit"):
            if mode in results:
                label = Path(run).name + ("" if mode == "standard" else f" ({mode.replace('_', ' ')})")
                print_row(label, results[mode])
