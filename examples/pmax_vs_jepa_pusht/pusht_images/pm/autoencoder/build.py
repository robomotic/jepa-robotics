"""Pack the scripts here into one private Kaggle script kernel. Takes the files that are not here from ../kaggle.
Usage: python build.py <kaggle username> ae
Then: kaggle kernels push -p pusht-pmax-ae --accelerator NvidiaTeslaT4 -t <max seconds>"""
import base64, json, os, sys
user, mode = sys.argv[1:3]; here = os.path.dirname(os.path.abspath(__file__)); slug = f'pusht-pmax-{mode.lower()}'; os.makedirs(slug, exist_ok=True)
F = {n: base64.b64encode(open(f'{here}/{n}' if os.path.exists(f'{here}/{n}') else f'{here}/../kaggle/{n}', 'rb').read()).decode() for n in ('main.sh', 'train_ae.py', 'pick.py', 'frames.py', 'convert.py', 'probe.py', 'requirements.txt')}
env = "e['SMOKE'] = '1'" if mode == 'smoke' else f"e['QUEUE'] = '{mode}'"
open(f'{slug}/run.py', 'w').write(f'''import base64, os, subprocess, sys
F = {json.dumps(F)}
os.makedirs('/kaggle/working/src', exist_ok=True)
for n, b in F.items(): open('/kaggle/working/src/' + n, 'wb').write(base64.b64decode(b))
assert subprocess.run('nvidia-smi -L', shell=True).returncode == 0, 'no GPU'
e = dict(os.environ); {env}
sys.exit(subprocess.run(['bash', '/kaggle/working/src/main.sh'], env=e).returncode)
''')
json.dump({"id": f"{user}/{slug}", "title": slug.replace('-', ' '), "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f'{slug}/kernel-metadata.json', 'w'), indent=1)
