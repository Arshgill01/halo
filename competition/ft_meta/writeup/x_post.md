Draft X post (not posted). Needs the writeup link.

We post-trained Meta's Muse-Glimmer-30B with White Circle's Halo to write Triton kernels: LoRA SFT on verified teacher kernels, then offline GRPO with a GPU verifier as the reward.

On 48 kernel tasks we wrote and froze before any model saw them, it got worse: 15.3% to 6.9% correct. It compiles twice as often, but it never learned to write output in a layout the training data didn't show.

No measured GSM8K regression. KernelBench L1: +3.3 pts, within noise.

We preregistered the eval and the model pick, and report every split, the losses included: <writeup link>
