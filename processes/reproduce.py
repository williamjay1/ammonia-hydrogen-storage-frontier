"""Verify the archive or recompute into a NEW directory using the current interpreter."""
from pathlib import Path
import argparse, sys, hashlib, subprocess, shutil, os

ROOT = Path(__file__).resolve().parent

def verify():
    hashes = (ROOT / 'SHA256SUMS').read_text('utf-8').splitlines()
    for line in hashes:
        expected, name = line.split('  ',1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('File changed: ' + name)
    print('Verified', len(hashes), 'files.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument('--verify',action='store_true')
    option.add_argument('--quick',type=Path,metavar='NEW_DIRECTORY')
    option.add_argument('--full',type=Path,metavar='NEW_DIRECTORY')
    args=parser.parse_args()
    if args.verify:
        verify()
        return
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    dst=(args.quick or args.full).resolve()
    if dst.is_relative_to(ROOT):
        raise ValueError('Choose a path outside the extracted supplement.')
    dst.mkdir(parents=True,exist_ok=False)
    for f in ROOT.glob('*.py'):
        shutil.copyfile(f,dst/f.name)
    shutil.copytree(ROOT/'inputs',dst/'inputs')
    (dst/'results').mkdir()
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MPLCONFIGDIR=str(dst/'plot-cache'), NUMBA_CACHE_DIR=str(dst/'jit-cache'),
               PYTHONIOENCODING='utf8')
    env.pop('SCIFIG_HOME',None)
    tasks=['run','diagnose','check','plateau','sizing']
    if args.full:
        tasks+=['integer','bounds','guard','flow','confirm','lp_check','pressure','ramp_I','ramp_window','paper_checks','figures']
    for task in tasks:
        print('Running', task, flush=True)
        subprocess.run([sys.executable,'-B',task+'.py'],cwd=dst,env=env,check=True)
    print('Completed',dst)
if __name__=='__main__':
    main()

