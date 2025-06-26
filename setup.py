import os
import sys

from setuptools import Extension, setup

extensions = []
if os.environ.get("QUIK_PURE_PYTHON") != "1":
    flags = (
        ["/std:c++17", "/fp:strict"]
        if sys.platform == "win32"
        else ["-std=c++17", "-fno-fast-math", "-ffp-contract=off"]
    )
    extensions.append(
        Extension(
            "quik._native_cpu",
            sources=["quik/_native_cpu.cpp"],
            depends=[
                "quik/_cpu_min_offset.h",
                "quik/_cpu_packed_row.h",
                "quik/_cpu_sparse_row.h",
                "quik/_cpu_quantize.h",
            ],
            extra_compile_args=flags,
            language="c++",
            optional=True,
        )
    )

setup(ext_modules=extensions)
