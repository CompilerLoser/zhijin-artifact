Pinned source subset from state-spaces/mamba a6a1dae6efbf804c9944a0c2282b437deb4886d8.
SOURCE.json records unmodified upstream file hashes; LICENSE retained. No package install
or CUDA extension build. Private einops0.8.1 wheel contents live ../python_deps with license
and source SHA. Total downloaded source/dependency data <1MB.
models/hnet_scan.py loads namespace packages without executing mamba_ssm/__init__.py,
which imports an unrelated optional selective_scan_cuda extension. Numerical scan source
is unchanged. IEEE FP32 dot precision is selected via TRITON_F32_DEFAULT=ieee; PyTorch's
allow_tf32 flag does not control bare tl.dot defaults. Private fixed rank cache directories
are under huwf/packages/hnet-triton-ieee, avoiding the observed missing shared-cache JSON.
For Mamba2, the loader removes only optional PyTorchModelHubMixin inheritance/import by AST;
no numerical method or parameter initialization is altered. Hub serialization is unavailable
through this isolated class. use_mem_eff_path=False uses existing official torch Conv1d
fallback; callers execute one document at a time to reset convolution and SSM states.
