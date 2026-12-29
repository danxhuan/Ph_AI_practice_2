import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parent / '.venv' / 'bin' / 'python'
DEVICE = 'cuda:0'
LABELS = {
    'baseline': None,
    'max_iters_500': None,
    'box_target_strong': 'env_cfg.reward_config.scales.box_target = 40.0',
    'qpos_strong': 'env_cfg.reward_config.scales.robot_target_qpos = 30.0',
    'no_floor_collision_x10': 'env_cfg.reward_config.scales.no_floor_collision = 2.5',
}


def setup_gpu():
    subprocess.run(['nvidia-smi', '-L'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    uv = [sys.executable, '-m', 'uv']
    subprocess.run([*uv, 'venv', '--allow-existing', '--python', '3.12', str(PYTHON.parents[1])], check=True)
    subprocess.run([*uv,'pip','install','--python',str(PYTHON),'-r',str(HERE/'requirements.txt')], check=True)
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    subprocess.run([str(PYTHON), '-c',
        'import torch, jax; from mujoco_playground import registry; '
        'assert torch.cuda.is_available() and jax.devices("cuda"); '
        'print(registry.get_default_config("PandaPickCube").reward_config.scales)'], check=True)


def execute(args, folder, log_name):
    """Сохраняю весь вывод, в ячейке оставляю ход работы и итоги."""
    with (folder/log_name).open('w', encoding='utf8') as log:
        with subprocess.Popen([str(PYTHON), '-u', *args], cwd=HERE, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                if any(word in line for word in ('Эпизод ', 'Итого:', 'Обучение завершено', 'Error:')):
                    print(line.rstrip())
                match = re.search(r'Learning iteration (\d+)/(\d+)', line)
                if match and int(match[1]) % 100 == 0:
                    print(f'Итерация {match[1]} из {match[2]}')
                    log.flush()
            status = process.wait()
    if status:
        raise RuntimeError((folder/log_name).read_text(encoding='utf8')[-1800:])


def evaluate(checkpoint):
    folder = checkpoint.parent
    video = folder / 'video.mp4'
    execute(['inference.py', '--checkpoint', str(checkpoint), '--episodes', '10',
             '--seed', '42', '--device', DEVICE, '--record', str(video)], folder, 'inference.txt')
    summary = (folder/'inference.txt').read_text(encoding='utf8')
    if not video.is_file() or not video.stat().st_size or 'success rate =' not in summary:
        raise RuntimeError('Проверка завершилась без видео или без итоговой строки.')
    return video


def check_weights(name, data):
    filename = 'model_499.pt' if name == 'max_iters_500' else 'model_1000.pt'
    expected = json.loads((HERE/'weights.json').read_text(encoding='utf8'))
    if hashlib.sha256(data).hexdigest() != expected[name]:
        raise ValueError(f'Выберите исходный файл weights/{name}/{filename}')
    folder = Path(tempfile.mkdtemp(prefix=name+'_'))
    checkpoint = folder/filename
    checkpoint.write_bytes(data)
    video = evaluate(checkpoint)
    archive = folder/(name+'.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        out.write(folder/'inference.txt', f'logs/{name}/inference.txt')
        out.write(video, f'videos/{name}.mp4')
    return video, archive


def train_source(name):
    source = (HERE/'train.py').read_text(encoding='utf8')
    change = LABELS[name]
    if not change:
        return source
    marker = 'raw_env = registry.load(ENV_NAME, config=env_cfg)'
    if source.count(marker) != 1:
        raise ValueError('Проверьте место создания среды в train.py')
    return source.replace(marker, change+'\n    '+marker)


def train(name, target, num_envs=4096, max_iters=1001):
    """Новый каталог запуска на Диске, исходный train.py остаётся прежним."""
    folder = target/'logs'/name
    folder.mkdir(parents=True, exist_ok=False)
    local = HERE/'logs'
    if local.exists() or local.is_symlink():
        raise FileExistsError('Для нового обучения заново запустите ячейку распаковки в Colab.')
    local.symlink_to(folder.parent, target_is_directory=True)
    script = HERE/f'train_{name}.py'
    script.write_text(train_source(name), encoding='utf8')
    execute([script.name, '--exp_name', name, '--num_envs', str(num_envs),
             '--max_iters', str(max_iters), '--save_interval','50','--seed','1',
             '--device', DEVICE], folder, 'training.txt')
    checkpoint = folder/f'model_{max_iters-1}.pt'
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    return evaluate(checkpoint)

