# vLLM with Qwen4 support for Jetson AGX Thor (JetPack 7.1, driver 580, CUDA 13.0).
# The base image ships the discrete-GPU forward-compatibility libcuda, which Tegra cannot load.
# Moving it aside lets the CUDA 13.2 user space run on the host driver (minor-version compatibility).
FROM vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
RUN mv /usr/local/cuda-13.2/compat /usr/local/cuda-13.2/compat.disabled && ldconfig
