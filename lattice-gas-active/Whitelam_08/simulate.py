"""Run newly specified points in the supplied fresh run directory."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
POINTS = ((20, 5), (40, 9), (70, 15))
STARTS = ('random', 'rectangle')

def run(work):
    archive = ROOT / 'reference' / '05_Whitelam_simulation.zip'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith('whitelam05/production/') or name.startswith('whitelam05/results/'):
                if not name.endswith('/'):
                    dst = work / 'Pe120' / Path(name).relative_to('whitelam05')
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(z.read(name))
        ref_path = 'whitelam05/production/random_2026112001/'
        reference = z.read(ref_path+'t100.i8'), z.read(ref_path+'trace.csv').splitlines()[:12]
    print('Pe 120 reference archive SHA256', hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
    for pe, rate in (*POINTS, (120, 25)):
        exe = work / f'sim_pe{pe}'
        subprocess.run(['g++','-std=c++17','-O3',f'-DFORWARD_RATE={rate}',str(ROOT/'sim.cpp'),'-o',str(exe)],check=True)
        subprocess.run([exe,'test'],check=True)
        if pe == 120:
            check = work / 'reference_replay'
            subprocess.run([exe,'random','2026112001','100',check],check=True)
            if (check/'t100.i8').read_bytes()!=reference[0]:
                raise ValueError('Pe 120 replay differs from archived snapshot; check compiler and RNG implementation.')
            import numpy as np
            from io import BytesIO
            np.testing.assert_allclose(np.loadtxt(check/'trace.csv',delimiter=',',skiprows=1),np.loadtxt(BytesIO(b'\n'.join(reference[1])),delimiter=',',skiprows=1),rtol=1e-10,atol=1e-12)
    jobs = []
    for pe, _ in POINTS:
        for g, start in enumerate(STARTS):
            for i in range(1,9):
                seed = 2026200000 + pe*100 + g*20 + i
                directory = work/f'Pe{pe}'/'production'/f'{start}_{seed}'
                jobs.append([work/f'sim_pe{pe}', start, str(seed), '10000', directory])
    workers = min(8, len(os.sched_getaffinity(0)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(subprocess.run, cmd, check=True) for cmd in jobs]
        for n, task in enumerate(as_completed(tasks),1):
            task.result()
            print(f'{n}/{len(jobs)} trajectories complete', flush=True)

if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
