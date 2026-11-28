"""Stage F (first version): local dashboard over the REAL saved results.

    uwinspect dashboard            ->  http://localhost:8501

Read-only: it never writes results and never uses the GPU (CUDA is hidden from it),
so it can run while models are training. On-demand detection runs on the CPU.
"""
