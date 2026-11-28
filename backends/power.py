"""Optional CPU plus GPU power. Missing hardware readings stay null."""
import re
import subprocess
import tempfile
from contextlib import contextmanager
from statistics import mean


@contextmanager
def power_sample():
    result = {}
    with tempfile.TemporaryFile(mode="w+") as samples:
        proc = subprocess.Popen(["sudo", "-n", "powermetrics", "--samplers", "gpu_power,cpu_power",
                                "-i", "500"], stdout=samples, stderr=subprocess.DEVNULL)
        try:
            yield result
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            samples.seek(0)
            pairs = []
            for block in re.split(r'\*\*\* Sampled system activity', samples.read()):
                readings = [re.search(fr'(?m)^{unit} Power:\s*([\d.]+) mW', block) for unit in ("CPU","GPU")]
                if all(readings):
                    pairs.append(sum(float(x.group(1)) for x in readings) / 1000)
            if pairs:
                result["watts"] = mean(pairs)
