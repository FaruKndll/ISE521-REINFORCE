"""ISE 521 – REINFORCE: iki boyutlu mekanizma ve CartPole deneyleri."""
from pathlib import Path
import argparse
import csv
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "sonuclar"
SEEDS = (42, 43, 44)
GAMMA = 0.99
ALPHA = 0.03
BATCH = 8
UPDATES = 80
SCALE = np.array([1., 1., 10., 1.])


def softmax(z):
    """Denklem (8): Softmax ile kararlı eylem olasılıkları."""
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def returns(rewards):
    """Denklem (1): G_t = r_(t+1) + gamma * G_(t+1)."""
    g = 0.
    result = np.empty(len(rewards))
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + GAMMA * g
        result[t] = g
    return result


def save(fig, name):
    """Şekilleri vektör PDF ve 300 DPI PNG biçiminde kaydet."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def synthetic():
    """Denklemler (10)–(13): tek örnek gradyanı ve baseline."""
    s = np.array([1., 0.])
    w = np.zeros((2, 2))  # 2 eylem x 2 durum özelliği
    p = softmax(w @ s)
    alpha = 0.2
    records = []
    samples = {}
    rng = np.random.default_rng(42)
    draws = rng.choice(2, size=10000, p=p)
    # Her yöntemde aynı başlangıç olasılıkları kullanılır.
    for b, name in [(0., "Standart"), (2., "Baseline")]:
        grads = []
        for a, reward in [(0, 3.), (1, 1.)]:
            onehot = np.eye(2)[a]
            # Dış çarpım: (2,) x (2,) -> (2,2)
            grad = (reward - b) * np.outer(onehot - p, s)
            new_p = softmax((w + alpha * grad) @ s)
            delta = np.log(new_p[a]) - np.log(p[a])
            records.append(dict(method=name, action=a, reward=reward,
                                baseline=b, before=p[a], after=new_p[a],
                                delta_log=delta))
            grads.append(grad)
        g = np.array(grads)[draws]
        samples[name] = float(g.var(axis=0).sum())
    # Deney 1: tek güncellemeden sonraki log-olasılık değişimi.
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, name in enumerate(("Standart", "Baseline")):
        vals = [r["delta_log"] for r in records if r["method"] == name]
        bars = ax.bar(np.arange(2) + (i - .5) * .34, vals, .34, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks([0, 1], ["Başarılı (G=3)", "Başarısız (G=1)"])
    ax.set_ylabel("Seçilen eylemin log-olasılık değişimi")
    ax.legend()
    save(fig, "01_log_olasilik")
    # Deney 2: aynı örnekler üzerinde gradyan varyansı.
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(list(samples), list(samples.values()), color=["#4477AA", "#228833"])
    ax.set_ylabel("Gradyan bileşenlerinin varyans toplamı")
    ax.set_title("Sabit politika ve durum, 10.000 örnek")
    save(fig, "02_varyans")
    # İki boyutlu sentetik durumlar: doğru eylem işaret toplamına bağlı.
    w = np.zeros((2, 2))
    for _ in range(100):
        states = rng.uniform(-1, 1, (32, 2))
        probs = softmax(states @ w.T)
        actions = (rng.random(32) >= probs[:, 0]).astype(int)
        optimal = (states.sum(axis=1) < 0).astype(int)
        reward = np.where(actions == optimal, 3., 1.)
        errors = np.eye(2)[actions] - probs
        w += .2 * ((errors * (reward - 2.)[:, None]).T @ states) / len(states)
    ticks = np.linspace(-1, 1, 120)
    xx, yy = np.meshgrid(ticks, ticks)
    states = np.stack((xx, yy), axis=-1)
    learned = softmax(states @ w.T)[..., 0]
    fig, ax = plt.subplots(figsize=(5.3, 4.3))
    im = ax.contourf(xx, yy, learned, levels=np.linspace(0, 1, 11),
                     cmap="RdBu", vmin=0, vmax=1)
    ax.plot(ticks, -ticks, "k--", label="Gerçek karar sınırı")
    ax.set(xlabel="Durum özelliği s₁", ylabel="Durum özelliği s₂",
           title="Öğrenilen politika: P(a=0 | s)")
    fig.colorbar(im, ax=ax, label="Eylem 0 olasılığı")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "03_sentetik_politika")
    with (OUT / "sentetik.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return {"updates": records, "variance": samples}


def features(state):
    """CartPole: dört girdiye sabit 1 eklenir; bias dahil 5 özellik."""
    return np.r_[np.asarray(state) * SCALE, 1.]


def critic_features(x):
    """Duruma bağlı baseline için doğrusal ve kare özellikler."""
    return np.column_stack((x, x[:, :4] ** 2))


def rollout(env, w, rng, seed):
    """Denklemler (5) ve (8): politikadan örnekleyerek yörünge oluştur."""
    state, _ = env.reset(seed=seed)
    xs, actions, rewards = [], [], []
    done = False
    while not done:
        x = features(state)
        z = x @ w
        p1 = 1. / (1. + np.exp(np.clip(z[0] - z[1], -60, 60)))
        action = int(rng.random() < p1)
        state, reward, terminated, truncated, _ = env.step(action)
        xs.append(x)
        actions.append(action)
        rewards.append(reward)
        done = terminated or truncated
    return np.array(xs), np.array(actions), np.array(rewards)


def train(seed, baseline):
    """Denklemler (14)–(16): batch gradyanı, regresyon ve Adam."""
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    w = np.zeros((5, 2))  # 5 özellik (bias dahil), 2 eylem
    critic = np.zeros(9)
    m, v = np.zeros_like(w), np.zeros_like(w)
    scores = []
    for step in range(1, UPDATES + 1):
        grad = np.zeros_like(w)
        data_x, data_g = [], []
        for k in range(BATCH):
            x, actions, rewards = rollout(
                env, w, rng, seed * 10000 + (step - 1) * BATCH + k)
            # Tamamlanan bölümün Monte Carlo getirileri.
            g = returns(rewards)
            p = softmax(x @ w)
            # Denklem (12): Baseline önceki batch deneyimlerinden öğrenilir.
            value = critic_features(x) @ critic if baseline else 0.
            advantage = g - value
            score = np.eye(2)[actions] - p
            weights = GAMMA ** np.arange(len(g)) * advantage
            grad += x.T @ (score * weights[:, None]) / BATCH
            scores.append(len(rewards))
            if baseline:
                data_x.append(critic_features(x))
                data_g.append(g)
        # Denklem (16): İki yöntemde de Adam ile gradyan çıkışı.
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad ** 2
        w += ALPHA * (m / (1 - .9 ** step)) / (
            np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        if baseline:
            # Denklem (15): Ridge regresyon ve yumuşatma.
            phi, target = np.vstack(data_x), np.concatenate(data_g)
            fit = np.linalg.solve(phi.T @ phi + 5 * np.eye(9),
                                  phi.T @ target)
            critic = .8 * critic + .2 * fit
    # Eğitimden ayrı başlangıç tohumları; aynı stokastik değerlendirme.
    eval_rng = np.random.default_rng(seed + 9000)
    eval_scores = [len(rollout(env, w, eval_rng, 800000 + seed * 100 + i)[2])
                   for i in range(20)]
    env.close()
    return scores, eval_scores


def cartpole():
    """Şekil 4 ve Tablo III: üç tohumlu eğitim/değerlendirme."""
    all_scores, evaluations = {}, {}
    fig, ax = plt.subplots(figsize=(7, 4))
    for baseline, name, color in [(False, "Standart", "#4477AA"),
                                  (True, "Baseline", "#228833")]:
        curves, evals = [], []
        for seed in SEEDS:
            scores, ev = train(seed, baseline)
            curves.append(scores)
            evals.append(ev)
            print(
                name, seed, "değerlendirme:",
                round(np.mean(ev), 1), flush=True,
            )
        a = np.array(curves)
        all_scores[name] = a
        evaluations[name] = np.array(evals)
        # Her 8 bölümün ortalaması; çizgi 3 seed ortalaması.
        blocks = a.reshape(len(SEEDS), UPDATES, BATCH).mean(axis=2)
        mean, std = blocks.mean(axis=0), blocks.std(axis=0)
        x = np.arange(1, UPDATES + 1) * BATCH
        ax.plot(x, mean, label=name, color=color)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=.13)
    ax.set(xlabel="Eğitim bölümü", ylabel="Ortalama bölüm ödülü",
           title="CartPole-v1: 3 seed, 8 bölüm/batch")
    ax.legend()
    save(fig, "04_cartpole_ogrenme")
    with (OUT / "cartpole.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "episode", "reward"])
        for name, a in all_scores.items():
            for seed, curve in zip(SEEDS, a):
                writer.writerows((name, seed, i + 1, x)
                                 for i, x in enumerate(curve))
    eval_path = OUT / "degerlendirme.csv"
    with eval_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "episode", "reward"])
        for name, a in evaluations.items():
            for seed, curve in zip(SEEDS, a):
                writer.writerows((name, seed, i + 1, x)
                                 for i, x in enumerate(curve))
    return {name: {"last_80_training_mean": float(a[:, -80:].mean()),
                   "eval_mean": float(evaluations[name].mean()),
                   "eval_seed_means": evaluations[name].mean(axis=1).tolist()}
            for name, a in all_scores.items()}


def main():
    """Deneyleri çalıştır ve arşiv dışına kaydet."""
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentetik", action="store_true",
        help="Yalnızca kontrollü sentetik deneyleri çalıştır.",
    )
    parser.add_argument(
        "--output", type=Path, default=OUT,
        help="Yeni sonuçların yazılacağı klasör.",
    )
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"synthetic": synthetic()}
    if not args.sentetik:
        result["cartpole"] = cartpole()
    (OUT / "ozet.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    versions = {}
    for name in ("numpy", "matplotlib", "gymnasium"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    metadata = {
        "python": sys.version, "platform": platform.platform(),
        "dependencies": versions, "numpy_config": np.show_config(mode="dicts"),
        "seeds": list(SEEDS),
    }
    (OUT / "ortam.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
