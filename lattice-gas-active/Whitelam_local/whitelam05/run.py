"""Build, validate, time pilot runs, and run the prespecified independent seeds."""
import os
import resource
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
subprocess.run(["g++", "-std=c++17", "-O3", "sim.cpp", "-o", "sim"], check=True)
subprocess.run(["./sim", "test"], check=True)

def launch(init, seed, end, directory):
    directory = Path(directory)
    if (directory / "timing.txt").exists():
        if int((directory / "timing.txt").read_text().splitlines()[-1].split()[0]) == end:
            return
    cmd = ["./sim", init, str(seed), str(end), str(directory)]
    if (directory / "checkpoint").exists():
        cmd.append("resume")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    for init,seed in [("random",2026112201),("rectangle",2026112202)]:
        launch(init,seed,100,Path("pilot")/init)
    costs = [float(p.read_text().split()[2]) for p in Path("pilot").glob("*/timing.txt")]
    estimate = max(costs)*100*16
    print(f"Pilot-based CPU estimate: {estimate:.2f} s",flush=True)
    if estimate > 8*3600:
        raise SystemExit("CPU time estimate exceeds the 8-core-hour budget")
    # Equal hard CPU limits per trajectory bound aggregate usage of fresh production jobs.
    resource.setrlimit(resource.RLIMIT_CPU,(1799,1799))
    jobs = [(init, start+i, 10000, Path("production")/f"{init}_{start+i}")
            for init,start in [("random",2026112001),("rectangle",2026112101)] for i in range(8)]
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(launch,*job) for job in jobs]
        for future in futures:
            future.result()
