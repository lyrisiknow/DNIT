"""绘制三行两列的节点规模对比图，每行对应一个指标。"""

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


BASE_DIR = Path(__file__).resolve().parent
FONT_SIZE = 16
NODE_RANGES = ((100, 300), (1000, 3000))
AUC_PATTERN = re.compile(r'^LFR_(.+)_n(\d+)auc$')
TIME_PATTERN = re.compile(r'^LFR_(.+)_n(\d+)$')


def read_jsonl(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_styles():
    # 字典保留样式文件中的模型顺序。
    styles = {}
    for entry in read_jsonl(BASE_DIR / 'model_style_config.jsonl'):
        name = entry['model_name']
        if name in styles:
            continue
        linestyle = entry['linestyle']
        if isinstance(linestyle, str) and linestyle.startswith('('):
            linestyle = ast.literal_eval(linestyle)
        styles[name] = {
            'color': entry['color'],
            'marker': entry['marker'],
            'linestyle': linestyle,
        }
    return styles


def load_data(filename, pattern, styles):
    data = defaultdict(dict)
    for entry in read_jsonl(BASE_DIR / filename):
        for key, value in entry.items():
            match = pattern.match(key)
            if match and match.group(1) in styles:
                name, node_count = match.groups()
                data[name][int(node_count)] = value
    return data


def create_figure():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'Liberation Serif'],
        'mathtext.fontset': 'stix',
    })
    styles = load_styles()
    auc_data = load_data('result_process.jsonl', AUC_PATTERN, styles)
    time_data = load_data('time_process.jsonl', TIME_PATTERN, styles)
    # 每行共享纵轴范围，便于直接比较两种节点规模下的同一指标。
    fig, axes = plt.subplots(3, 2, figsize=(11, 13), sharey='row')
    legend_handles = {}
    metrics = ('ROC-AUC score', 'PR-AUC score', 'Time (seconds)')

    for row, ylabel in enumerate(metrics):
        for col, (lower, upper) in enumerate(NODE_RANGES):
            ax = axes[row, col]
            data = time_data if row == 2 else auc_data
            nodes = set()
            for name, style in styles.items():
                points = data.get(name, {})
                sorted_nodes = sorted(n for n in points if lower <= n <= upper)
                if not sorted_nodes:
                    continue
                nodes.update(sorted_nodes)
                values = [
                    points[n] if row == 2 else points[n][row]
                    for n in sorted_nodes
                ]
                line, = ax.plot(
                    sorted_nodes, values, **style,
                    markersize=5.5, linewidth=1.8, label=name,
                )
                legend_handles.setdefault(name, line)

            ax.set_xticks(sorted(nodes))
            ax.set_xlabel('Network size', fontsize=FONT_SIZE, labelpad=6)
            ax.set_ylabel(ylabel, fontsize=FONT_SIZE, labelpad=6)
            ax.tick_params(axis='both', labelsize=FONT_SIZE - 2, labelleft=True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(2)
            ax.spines['bottom'].set_linewidth(2)
            if row == 2:
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0,)))
                ax.yaxis.set_minor_locator(ticker.NullLocator())

    names = [name for name in styles if name in legend_handles]
    if names:
        fig.legend(
            handles=[legend_handles[name] for name in names], labels=names,
            loc='upper center', ncol=(len(names) + 1) // 2,
            bbox_to_anchor=(0.5, 0.99),
            frameon=True, fontsize=FONT_SIZE - 2,
        )
    fig.subplots_adjust(
        top=0.90, bottom=0.06, left=0.10, right=0.98,
        hspace=0.42, wspace=0.30,
    )
    return fig, axes


def main():
    fig, _ = create_figure()
    for extension in ('png', 'pdf'):
        fig.savefig(
            BASE_DIR / f'auc_time_node_3x2.{extension}',
            dpi=300, bbox_inches='tight', pad_inches=0.05,
        )
    plt.show()


if __name__ == '__main__':
    main()
