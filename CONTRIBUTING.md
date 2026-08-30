# Contributing

Contributions are welcome, especially compatibility fixes for new `whichllm` releases.

1. Fork the repository and create a branch.
2. Keep tests network-free and model-download-free.
3. Preserve the rule that an old model is removed only after a new download succeeds.
4. Run `python3 -m unittest discover -s tests -v`.
5. Open a focused pull request with the tested `whichllm` version noted.

Never commit Hugging Face tokens, downloaded model files, or a real local state file.
