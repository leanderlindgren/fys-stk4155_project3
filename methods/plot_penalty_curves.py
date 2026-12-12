import matplotlib.pyplot as plt
import numpy as np

epochs = np.arange(1, 1001)

tol = 1e-3

C_CNN = "#0011FF"
C_NN = "#025A00"
C_LOGREG = "#EE8700"
alpha=0.4

def forward(x):
    return -np.log(1 - x + tol)

def inverse(x):
    return 1 + tol - np.exp(-x)

fig, ax = plt.subplots()

data = np.load("logistic_regression/graded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of logistic regression for different\ngraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_logreg_graded_full.png")

fig, ax = plt.subplots()

data = np.load("logistic_regression/ungraded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of logistic regression for different\nungraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_logreg_ungraded_full.png")

fig, ax = plt.subplots()

data = np.load("neural_network/graded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of neural network for different\ngraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_nn_graded_full.png")

fig, ax = plt.subplots()

data = np.load("neural_network/ungraded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of neural network for different\nungraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_nn_ungraded_full.png")

fig, ax = plt.subplots()

data = np.load("convolutional_neural_network/graded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of convolutional neural network for different\ngraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_cnn_graded_full.png")

fig, ax = plt.subplots()

data = np.load("convolutional_neural_network/ungraded_selection_full.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of convolutional neural network for different\nungraded $\\ell^1$ penalties $\\lambda$, full dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_cnn_ungraded_full.png")

fig, ax = plt.subplots()

data = np.load("logistic_regression/graded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of logistic regression for different\ngraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_logreg_graded_split.png")

fig, ax = plt.subplots()

data = np.load("logistic_regression/ungraded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of logistic regression for different\nungraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_logreg_ungraded_split.png")

fig, ax = plt.subplots()

data = np.load("neural_network/graded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of neural network for different\ngraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_nn_graded_split.png")

fig, ax = plt.subplots()

data = np.load("neural_network/ungraded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of neural network for different\nungraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_nn_ungraded_split.png")

fig, ax = plt.subplots()

data = np.load("convolutional_neural_network/graded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of convolutional neural network for different\ngraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_cnn_graded_split.png")

fig, ax = plt.subplots()

data = np.load("convolutional_neural_network/ungraded_selection_split.npz")
accs = data["accs"][(0, 1, 3, 5, 7, 9, 11, 13, 15), :]
lambdas = data["lambdas"][(0, 1, 3, 5, 7, 9, 11, 13, 15),]

for acc, lmbd in zip(accs, lambdas):
    if lmbd == 0:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", zorder=10)
    else:
        ax.plot(epochs, acc, label=f"$\\lambda = {lmbd}$", alpha=alpha)

ax.legend()
ax.set_title("Accuracy of convolutional neural network for different\nungraded $\\ell^1$ penalties $\\lambda$, split dataset")
ax.set_yscale("function", functions=(forward, inverse))
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
plt.savefig("../results/penalty_comparison_cnn_ungraded_split.png")