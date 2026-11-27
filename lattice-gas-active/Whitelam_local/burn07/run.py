from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,time
root=Path(__file__).resolve().parent
subprocess.run(['g++','-std=c++17','-O3',str(root/'sim.cpp'),'-o',str(root/'sim')],check=True)
subprocess.run([str(root/'sim'),'test'],check=True)
def launch(job):
    group,seed=job;target=root/'validation'/f'{group}_{seed}'
    subprocess.run([str(root/'sim'),group,str(seed),'7500',str(target)],check=True)
if __name__=='__main__':
    start=time.perf_counter()
    jobs=[(g,base+i) for i in range(16) for g,base in [('random',2026120101),('rectangle',2026120201)]]
    with ThreadPoolExecutor(8) as pool:list(pool.map(launch,jobs))
    print('Elapsed seconds',time.perf_counter()-start)
