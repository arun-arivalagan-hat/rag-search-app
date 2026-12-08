"""Learning demo: inference, prediction, accuracy, underfitting and overfitting, with real numbers.

    python scripts/demo_ml_basics.py

Needs only numpy. Nothing here touches the RAG app; it is a standalone lesson.
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.simplefilter("ignore")          # polyfit warns when a curve is far too flexible; that is the point of part 3
rng = np.random.default_rng(0)


def heading(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


# ---------------------------------------------------------------- 1. training vs inference vs prediction
heading("1. TRAINING, then INFERENCE (making a prediction)")
# Pretend we measured plant height (cm) after some days of growth.
days = np.array([1, 2, 3, 4, 5, 6], dtype=float)
height = np.array([2.1, 4.2, 5.8, 8.1, 9.9, 12.2])

slope, intercept = np.polyfit(days, height, 1)          # TRAINING: find the two numbers that fit the data
print(f"training  -> the model learned: height = {slope:.2f} * days + {intercept:.2f}")
print("            (these two numbers are the model's 'weights'. Training only happens once.)")

for d in (7, 10):                                       # INFERENCE: use the fixed numbers on NEW input
    print(f"inference -> day {d:>2}: predicted height = {slope * d + intercept:.1f} cm   <- this is a PREDICTION")
print("            No learning happens here. The numbers are frozen; we only apply them.")


# ---------------------------------------------------------------- 2. accuracy
heading("2. ACCURACY = how many predictions were right")
truth = np.array(["spam", "spam", "ok", "ok", "ok", "spam", "ok", "ok", "spam", "ok"])
guess = np.array(["spam", "ok",   "ok", "ok", "spam", "spam", "ok", "ok", "spam", "ok"])
correct = (truth == guess)
print("truth :", " ".join(f"{t:>4}" for t in truth))
print("guess :", " ".join(f"{g:>4}" for g in guess))
print("right :", " ".join(f"{'yes' if c else 'NO':>4}" for c in correct))
print(f"accuracy = {correct.sum()} right / {len(correct)} total = {correct.mean():.0%}")
print("Tip: 90% sounds great, but if 90% of mail is 'ok', a model that ALWAYS says 'ok' also scores 90%.")
print("     So always ask: what would a lazy guess score? (Your agent evaluation compared against plain search for this reason.)")


# ---------------------------------------------------------------- 3. under / good / over fitting (a curve)
heading("3. UNDERFITTING vs OVERFITTING (fitting a curve to noisy points)")
def truth_curve(x):
    return np.sin(2 * np.pi * x)

x_train = np.sort(rng.uniform(0, 1, 15))
y_train = truth_curve(x_train) + rng.normal(0, 0.25, 15)           # real data is noisy
x_test = np.sort(rng.uniform(0, 1, 300))
y_test = truth_curve(x_test) + rng.normal(0, 0.25, 300)             # new data the model has never seen

def mse(a, b):
    return float(np.mean((a - b) ** 2))

NOISE = 0.25 ** 2          # the data has noise of 0.25, so even a perfect model keeps an error of about 0.06
print(f"(noise floor = {NOISE:.3f}: the best any model can do on this noisy data)")
print(f"{'model':<26}{'train error':>12}{'test error':>12}   verdict")
rows = [(1, "straight line (too simple)"), (4, "gentle curve (about right)"), (12, "wiggly curve (too flexible)")]
for degree, label in rows:
    coef = np.polyfit(x_train, y_train, degree)
    train_err = mse(np.polyval(coef, x_train), y_train)
    test_err = mse(np.polyval(coef, x_test), y_test)
    if train_err > 2 * NOISE:
        verdict = "UNDERFIT: bad on both"
    elif test_err > 4 * NOISE:
        verdict = "OVERFIT: great on train, bad on new data"
    else:
        verdict = "GOOD: test error close to the noise floor"
    print(f"{label:<26}{train_err:>12.3f}{test_err:>12.3f}   {verdict}")
print("\nReading it: lower error is better. The test column is the one that matters, because it is new data.")


# ---------------------------------------------------------------- 4. the same idea with accuracy (k-nearest neighbours)
heading("4. THE SAME STORY WITH ACCURACY (a classifier, 3 settings)")
def make_data(n):
    X = rng.uniform(0, 1, (n, 2))
    y = (X[:, 0] + X[:, 1] > 1.0).astype(int)        # the true rule: points above the diagonal are class 1
    flip = rng.uniform(0, 1, n) < 0.15               # 15% of labels are wrong, like messy real data
    return X, np.where(flip, 1 - y, y)

X_train, y_train2 = make_data(100)
X_test, y_test2 = make_data(2000)

def knn_predict(X_known, y_known, X_new, k):
    """Each new point votes with its k closest known points."""
    dist = ((X_new[:, None, :] - X_known[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(dist, axis=1)[:, :k]
    return (y_known[nearest].mean(axis=1) > 0.5).astype(int)

print(f"{'setting':<34}{'train acc':>10}{'test acc':>10}   verdict")
for k, label in [(100, "k=100 (ignores the details)"), (15, "k=15 (balanced)"), (1, "k=1 (memorises every point)")]:
    train_acc = float((knn_predict(X_train, y_train2, X_train, k) == y_train2).mean())
    test_acc = float((knn_predict(X_train, y_train2, X_test, k) == y_test2).mean())
    if k == 100:
        verdict = "UNDERFIT: same guess for everyone"
    elif train_acc - test_acc > 0.12:
        verdict = "OVERFIT: perfect on train, worse on new"
    else:
        verdict = "GOOD: train and test close"
    print(f"{label:<34}{train_acc:>10.0%}{test_acc:>10.0%}   {verdict}")
print("\nWith 15% wrong labels, nobody can pass 85% on new data. k=1 even learns the wrong labels by heart.")


# ---------------------------------------------------------------- 5. link to the RAG project
heading("5. WHERE THESE WORDS APPEAR IN YOUR RAG PROJECT")
print("""  training     MiniLM was trained by others on huge text. You never train it.
  inference    every time your code calls model.encode(chunk) or asks Gemini a question.
  prediction   the vector, the reranker score, or the next word Gemini writes.
  accuracy     your evaluation: 'found the right passage 8/8', 'refused junk 4/4'.
  overfitting  tuning your prompt or cutoff until the 12 test questions pass, but failing real users.
               (This is why the question set must be bigger and kept separate from the tuning.)
  underfitting a model too small or too simple to separate topics, e.g. a cutoff so loose that junk passes.""")
