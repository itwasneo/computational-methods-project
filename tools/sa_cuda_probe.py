"""Owner-operated CUDA compatibility probe; run only inside an approved allocation."""

import json
import os
import platform
import subprocess
import sys


def main():
    import numba
    import numpy as np
    from numba import cuda

    report = {
        "platform": platform.platform(), "python": sys.version, "numba": numba.__version__,
        "numpy": np.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "simulator": bool(numba.config.ENABLE_CUDASIM),
        "available": False, "kernel_verified": False, "iris_v100_cuda12_compatible": False, "devices": [],
    }
    if report["simulator"]:
        report["error"] = "CUDA simulator is not hardware evidence"
        print(json.dumps(report, indent=2))
        return 2
    try:
        for label, command in (
            ("host_nvidia_smi_inventory", ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
                                           "--format=csv,noheader,nounits"]),
            ("nvcc_version", ["nvcc", "--version"]),
        ):
            try:
                observation = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
                report[label] = {"returncode": observation.returncode, "stdout": observation.stdout.strip(),
                                 "stderr": observation.stderr.strip()}
            except (OSError, subprocess.SubprocessError) as error:
                report[label] = {"error": str(error)}
        report["available"] = bool(cuda.is_available())
        if not report["available"]:
            report["error"] = "CUDA device or driver unavailable"
            print(json.dumps(report, indent=2))
            return 2
        report["runtime_version"] = list(cuda.runtime.get_version())
        report["driver_version"] = list(cuda.cudadrv.driver.driver.get_version())
        for index in range(len(cuda.gpus)):
            with cuda.gpus[index]:
                device = cuda.get_current_device()
                name = device.name
                report["devices"].append({
                    "logical_index": index,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "compute_capability": list(device.compute_capability),
                })

                @cuda.jit
                def square(values):
                    i = cuda.grid(1)
                    if i < values.size:
                        values[i] *= values[i]

                values = np.arange(16, dtype=np.int64)
                device_values = cuda.to_device(values)
                square[1, 32](device_values)
                cuda.synchronize()
                actual = device_values.copy_to_host()
                if not np.array_equal(actual, values * values):
                    raise ArithmeticError(f"CUDA result mismatch on logical device {index}")
        report["kernel_verified"] = bool(report["devices"])
        report["iris_v100_cuda12_compatible"] = (
            report["kernel_verified"] and report["runtime_version"][0] == 12
            and all("V100" in item["name"] and item["compute_capability"] == [7, 0]
                    for item in report["devices"])
        )
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(report, indent=2))
    return 0 if report["kernel_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
