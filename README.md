# Strata for the Radeon RX 9060 XT

Run Qwen4-35B-A3B locally on a 16 GB Radeon RX 9060 XT. This fork includes a tuned Linux HIP engine, a web chat, and a local API for text and images.

**[Build and run the fork](rx9060/README.md)**

On a Ryzen 5 9600X with 32 GB RAM and the same ISTA-DASLab IQ3_XXS weights, the fork averaged **116 tokens/s** writing replies with thinking off. Stock Strata v0.2.29 averaged **80 tokens/s**. With thinking on, the fork averaged **115 tokens/s** and stock averaged **82 tokens/s**. The two launchers used different context limits and settings. Two text-prediction tests found no measurable perplexity change. Coding and reasoning task accuracy was untested.

![Average reply speed on the RX 9060 XT with thinking off and on. The chart compares stock, stock with the ROCm memory setting, and the fork.](rx9060/figures/reply-speed.png)

Based on [upstream Strata](https://github.com/Niko1221/Strata). Distributed under the [MIT license](LICENSE).
