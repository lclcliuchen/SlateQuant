import os
import sys

from setuptools import Extension, setup

extensions = []
if os.environ.get("SLATEQUANT_PURE_PYTHON") != "1":
    flags = (
        ["/std:c++17", "/fp:strict"]
        if sys.platform == "win32"
        else ["-std=c++17", "-fno-fast-math", "-ffp-contract=off"]
    )
    extensions.append(
        Extension(
            "slatequant._native_cpu",
            sources=["slatequant/_native_cpu.cpp"],
            depends=[
                "slatequant/_cpu_min_offset.h",
                "slatequant/_cpu_packed_row.h",
                "slatequant/_cpu_sparse_row.h",
                "slatequant/_cpu_quantize.h",
            ],
            extra_compile_args=flags,
            language="c++",
            optional=True,
        )
    )

setup(ext_modules=extensions)
