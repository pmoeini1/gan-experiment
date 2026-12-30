# Looped vs regular CNN generators in a small GAN

Can a GAN generator that reuses one convolutional block several times match one with separate layers? And does it help to add gates that control each pass?

Four small generators learn to make 14x14 MNIST digits. Each trains against its own copy of the same discriminator design.

## Results

- **Looping matched a regular CNN with about the same number of parameters.** `loop` and `regular_small` scored about the same.
- **The gates didn't help.** `gated_loop` scored worse than the plain `loop` on all three seeds.
- **The `regular` result isn't a fair verdict.** Its discriminator stopped telling real from fake early in training, so its score says more about that pairing than about the architecture.

<!-- results:start -->
| Model | Params | Distance (mean ± SD) | Seed 1 | Seed 2 | Seed 3 | Digits | Confident | Avg passes | Real-fake gap |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| regular | 44,857 | 16.7 ± 0.7 | 16.6 | 17.4 | 16.1 | 10/10 | 68% | 6.0 | -0.0001 |
| regular_small | 21,409 | 10.0 ± 0.9 | 9.1 | 10.9 | 10.0 | 10/10 | 66% | 6.0 | 0.0119 |
| loop | 21,337 | 9.8 ± 1.0 | 9.5 | 8.9 | 10.8 | 10/10 | 68% | 6.0 | 0.0050 |
| gated_loop (weighted) | 21,882 | 12.7 ± 1.8 | 12.9 | 10.9 | 14.4 | 10/10 | 65% | 3.6 | 0.0033 |
| gated_loop (early exit) | 21,882 | 16.6 ± 1.1 | 17.9 | 16.3 | 15.7 | 10/10 | 62% | 3.5 | 0.0033 |
<!-- results:end -->

- **Distance:** Fréchet distance to real digits, using features from a small MNIST classifier. Lower is better; real images that the classifier never saw score 0.8.
- **Digits:** how many of the 10 digits the model makes (lowest of the three seeds).
- **Confident:** share of samples the classifier labels with at least 90% confidence. For real images it's 94%.
- **Avg passes:** block passes per image. For `gated_loop (weighted)` it's the average exit step the gate predicts; that mode still computes all six passes, so only early exit saves work.
- **Real-fake gap:** how much higher the discriminator scored real images than generated ones over the last 2,000 steps. Near zero means it could no longer tell them apart.

![Distance to real digits for each model and seed](results/distances.png)

### Examples

These are the first eight images from each run, not hand-picked. All runs use the same noise.

![Generated digits from every model and seed, with real MNIST digits for comparison](results/samples.png)

### Exit gate

During training, the output is an average of all six passes, weighted by the exit gate. For early exit, each image stops once its total exit probability reaches 50%.

![How much weight each pass gets, and where images stop with early exit](results/exit_steps.png)

The gate mostly learned one depth for all images instead of adapting to each one. Stopping early saved passes but made the images worse, probably because the model was trained on the blend rather than on any single pass.

## Models

All generators share the same layers before and after the body. Only the body differs:

| Model | Body | Channels |
|---|---|--:|
| `regular` | 6 separate blocks: `h = h + F_i(h)` | 16 |
| `regular_small` | 6 separate blocks, about as many parameters as the loops | 8 |
| `loop` | 1 block, 6 passes: `h = h + F(h)` | 16 |
| `gated_loop` | 1 block, up to 6 passes: `h = h + g * F(h)` | 16 |

- **Message gate (`g`):** decides how much of each update to accept, per channel and pixel.
- **Exit gate:** gives each image a chance of stopping after each pass. A small cost per pass discourages using all six.

## Setup

- **Training:** hinge loss, Adam (learning rate 2e-4, betas 0 and 0.9), batch size 128, 10,000 steps, and seeds 1, 2 and 3.
- **Same conditions:** for a given seed, every model gets the same starting discriminator, real images and noise, in the same order.
- **Scoring:** 10,000 samples per run, made with a running average of the generator's weights.
- **Tuning:** settings were chosen on seed 0, which isn't in the results. An exit cost of 0.001 was used because no cost pushed the gate to all 6 passes, while 0.01 or more pushed it to about 1.

## Limitations

- **Weak discriminator:** it has only about 5,000 parameters. It failed against `regular` and may have limited the other models too. 
- **Few seeds:** three per model is enough to see large gaps, not small ones. On the tuning seed, `loop` and `gated_loop` scored about the same.
- **Same parameters isn't same compute:** `loop` is twice as wide as `regular_small`, so it does more work per image.
- **Small and easy task:** these results may not carry over to larger images or models.
