"""F4(a) LBP + SVM baseline (classical, C5) and the FFT logistic-regression cue."""
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def train_lbp_svm(X, y, C=0.5, seed=0):
    """Explicit chi^2 feature map + linear SVM: the histogram-kernel SVM, but scalable to 30k."""
    model = make_pipeline(AdditiveChi2Sampler(sample_steps=2), StandardScaler(),
                          LinearSVC(C=C, class_weight="balanced", max_iter=20000, random_state=seed))
    return model.fit(X, y)


def train_fft_lr(X, y, C=1.0, seed=0):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed))
    return model.fit(X, y)
