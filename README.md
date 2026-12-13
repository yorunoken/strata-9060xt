# Strata for the Radeon RX 9060 XT

Run Qwen4-35B-A3B locally on a 16 GB Radeon RX 9060 XT. This fork includes a tuned Linux HIP engine, a web chat, and a local API for text, images and video.

**[Build and run the fork](rx9060/README.md)**

## Performance with 512K context headroom

In the rx9060.16 benchmarks, the fork averaged **116 tokens/s** writing replies with thinking off and **115 tokens/s** with thinking on, with its context limit set to **524,288 tokens (512K)**. Stock Strata v0.2.29 averaged **80** and **82 tokens/s** respectively with a 262,144-token (256K) limit. Both ran on the same RX 9060 XT and Ryzen 5 9600X with 32 GB RAM. The fork and stock used their respective launcher settings.

![Average reply speed in tokens per second. Thinking off: stock 80.3, fork 116.2. Thinking on: stock 81.6, fork 115.3.](rx9060/figures/reply-speed.png)

**Reading prompts.** Each run read fresh prompts of about 4K, 16K and 30K tokens. At 30K, the fork read 3,479 and 3,856 tokens/s across its two runs. The 512K figure is the available context window.

![Prompt throughput for both runs at 4K, 16K and 30K. The fork was faster than stock at each length.](rx9060/figures/prompt-speed.png)

**Prediction quality.** Perplexity changed by +0.08% on reply text and −0.30% on replies following a 16K prompt. Both 95% confidence intervals included zero. These tests measured text prediction. Coding and reasoning tasks were outside their scope.

![Perplexity change against stock. The 95% intervals span −1.14% to +1.20% on reply text and −0.91% to +0.28% after a 16K prompt.](rx9060/figures/quality-against-stock.png)

Both engines used the same ISTA IQ3_XXS model weights and the same Unsloth IQ4_NL n-gram table for these measurements. The current install guide uses ISTA’s BF16 n-gram table. Its performance and prediction quality have not been benchmarked here.

Based on [upstream Strata](https://github.com/Niko1221/Strata). The [upstream README](README.upstream.md) covers the stock releases and other models. Distributed under the [MIT license](LICENSE).
