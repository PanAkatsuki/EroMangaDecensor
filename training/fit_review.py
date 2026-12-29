"""用局部数值特征训练二次验证器。此脚本不扫描目录、不读取原图。"""
from pathlib import Path
import numpy as np


def train(x, y, weights, rounds=96, depth=4):
    """分位数分箱的二分类梯度提升。树中只保留特征编号、分裂阈值和叶子得分。"""
    rng = np.random.default_rng(301)
    features = x.shape[1]
    bins = 48
    edges = np.quantile(x, np.arange(1, bins)/bins, axis=0).T.astype('f')
    ids = np.stack([np.searchsorted(edge, col, 'right') for edge, col in zip(edges, x.T)])
    ids = np.ascontiguousarray(ids + np.arange(features)[:, None]*bins, dtype=np.int32)
    scores = np.zeros(len(x))
    forest = np.zeros((rounds, 2 << depth, 3), dtype='f')
    for tree in forest:
        prob = 1/(1+np.exp(-scores))
        grad = weights*(y-prob)
        hess = weights*prob*(1-prob)

        def build(index, node):
            total, mass = grad[index].sum(), hess[index].sum()
            if node < 1 << depth and mass > 3:
                cols = rng.choice(features, size=22, replace=False)
                groups = np.ascontiguousarray(ids[np.ix_(cols, index)]).ravel()
                def hist(values):
                    counts = np.bincount(groups, np.tile(values[index], len(cols)), minlength=features*bins)
                    return counts.reshape(features, bins)[cols].cumsum(1)[:, :-1]
                g, h = hist(grad), hist(hess)
                gain = g*g/(h+1) + (total-g)**2/(mass-h+1) - total**2/(mass+1)
                gain[(h < 1.1) | (h > mass-1.1)] = 0
                i, j = np.unravel_index(gain.argmax(), gain.shape)
                if gain[i, j] > .075:
                    f = cols[i]
                    threshold = edges[f, j]
                    mask = x[index, f] < threshold
                    tree[node] = f, threshold, 0
                    build(index[mask], node*2)
                    build(index[~mask], node*2+1)
                    return
            tree[node] = -1, 0, .14*total/(mass+1)
            scores[index] += tree[node, 2]

        build(np.arange(len(x)), 1)
    return forest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('samples', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with np.load(args.samples, allow_pickle=False) as data:
        result = train(data['features'], data['labels'], data['weights'])
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, trees=result)
