# jlens-small-models
Anthropic's jacobian-lens pointed at four small open models on one 12 GB consumer GPU. Gemma 4 12B has the global-workspace bottleneck (~6 of 3840 directions); Pythia, trained from scratch, doesn't (459); Gemma 3 4B has it before post-training. Figures rebuild from the shipped logs — no GPU needed.
