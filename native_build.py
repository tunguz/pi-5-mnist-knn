"""Build the AArch64 kernels and their C interface on the Pi 5."""

import os
from pathlib import Path
import platform
import subprocess

SOURCE = Path(__file__).resolve().parent


def build_library(destination):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise RuntimeError("Run on 64-bit Arm Linux on a Cortex-A76 with NEON dot product")
    headers = os.environ.get("KNN5_LIBC_HEADERS")
    include_flags = []
    library_flags = []
    if headers:
        include = Path(headers) / "usr/include"
        if not (include / "stdint.h").is_file():
            raise RuntimeError("KNN5_LIBC_HEADERS must point to an extracted libc6-dev package")
        include_flags = ["-isystem", str(include / "aarch64-linux-gnu"), "-isystem", str(include)]
        # The kernels and interface have no initialization routines. Link
        # directly against the system runtime when startup objects are absent.
        library_flags = ["-nostdlib", "-Wl,-z,defs", "-l:libc.so.6"]
    subprocess.run(
        ["gcc", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         "-mcpu=cortex-a76", "-Wl,-Bsymbolic-functions", *include_flags,
         *(str(SOURCE / filename) for filename in (
             "knn5_mnist_neon.S", "knn5_mnist_fit_f32_neon.S",
             "knn5_api.c", "knn5_mnist_reference.c",
         )),
         *library_flags, "-o", str(destination)],
        check=True,
    )
