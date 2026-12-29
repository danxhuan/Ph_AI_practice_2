"""Графики по сохранённым данным экспериментов PandaPickCube."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
COLORS = {
    'baseline': '#234986',
    'max_iters_500': '#b14d0f',
    'box_target_strong': '#087f70',
    'qpos_strong': '#80519b',
    'no_floor_collision_x10': '#42731b',
}


def read_rows(file):
    with (ROOT / file).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def learning_curves(window=20):
    """Тонкие линии — значения в логе. Сглаживание только внутри запуска."""
    runs = {name: [] for name in COLORS}
    for row in read_rows('curves.csv'):
        runs[row['experiment']].append((int(row['iteration']), float(row['mean_reward'])))

    panels = [
        ('Длительность обучения', ('baseline', 'max_iters_500')),
        ('Вес награды за перенос и за позу', ('box_target_strong', 'qpos_strong')),
        ('Контакт с поверхностью', ('baseline', 'no_floor_collision_x10')),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.3), sharex=True, layout='constrained')
    for ax, (title, group) in zip(axes, panels):
        for name in group:
            x, y = np.array(runs[name]).T
            avg = np.convolve(y, np.ones(window) / window, mode='valid')
            ax.plot(x, y, color=COLORS[name], lw=.8, alpha=.28)
            ax.plot(x[window-1:], avg, color=COLORS[name], label=name, lw=2)
        ax.set_title(title, loc='left', fontsize=12, pad=7)
        ax.set(xlim=(0, 1000), ylabel='mean_reward')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#bac6d0')
        ax.grid(axis='y', color='#e6eaef')
        ax.set_axisbelow(True)
        ax.legend(loc='lower right', framealpha=.96, edgecolor='none', fontsize=9)
        ax.tick_params(labelbottom=True)
    axes[-1].set_xlabel('Итерация')
    return fig


def episode_grid():
    """Для каждого эпизода показано конечное расстояние в сантиметрах."""
    rows = read_rows('episodes.csv')
    names = list(dict.fromkeys(r['experiment'] for r in rows))
    fig, ax = plt.subplots(figsize=(10, 3.1), layout='constrained')
    ax.set(xlim=(-.53,10.65), ylim=(len(names)-.42, -.75))
    for i, name in enumerate(names):
        data = [r for r in rows if r['experiment'] == name]
        for r in data:
            j = int(r['episode']) - 1
            color = '#d8eee8' if r['success'] == '1' else '#fae0d0'
            ax.add_patch(Rectangle((j-.48,i-.45), .96, .9, color=color, lw=0))
            value = f"{float(r['distance_m'])*100:.1f}".replace('.', ',')
            ax.text(j, i, value, ha='center', va='center', color='#112c40', fontsize=10)
        hits = sum(int(r['success']) for r in data)
        ax.text(10, i, f'{hits}/{len(data)}', ha='center', va='center', weight='bold')
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(11), [*map(str,range(1,11)), 'SR'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Расстояние до цели в конце каждого эпизода, см', loc='left', pad=15)
    ax.set_xlabel('Зелёный — меньше 5 см. Оранжевый — 5 см и больше.', labelpad=10)
    return fig

