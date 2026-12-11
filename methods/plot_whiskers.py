import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from itertools import product
from types import NoneType

C_CNN = "#0011FF"
C_NN = "#025A00"
C_NN_L = "#FF4800"
C_LOGREG = "#EE8700"

def plot_accuracy(acc_nn, acc_nn_large, acc_cnn):
    model_order = ["Neural Network", "Large\nNeural Network", "Convolutional\nNeural Network"]
    fig, ax = plt.subplots(1, 1)

    acc_nn = acc_nn.max(axis=1)
    acc_nn_large = acc_nn_large.max(axis=1)
    acc_cnn = acc_cnn.max(axis=1)

    print(acc_nn)
    print(acc_nn_large)
    print(acc_cnn)

    table = np.empty((50, 3))
    table[:, 0] = acc_nn
    table[:, 1] = acc_nn_large
    table[:, 2] = acc_cnn

    bplot = ax.boxplot(
        table,
        medianprops=dict(color='black', linewidth=1),
        patch_artist=True,
        flierprops={'markersize': 4}
    )

    colors = [C_NN, C_NN_L, C_CNN]

    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)

    ax.set_ylabel("Accuracy")

    ax.set_xticklabels(model_order)

    return fig, ax

data = np.load("neural_network/history_full.npz")
accs_nn = data["accs"]
data = np.load("neural_network/history_large_full.npz")
accs_nn_large = data["accs"]
data = np.load("convolutional_neural_network/history_full.npz")
accs_cnn = data["accs"]

fig, ax = plot_accuracy(accs_nn, accs_nn_large, accs_cnn)
ax.set_title("Model comparison, boxplot, full dataset")
plt.savefig("../results/models_boxplot_full.png")

data = np.load("neural_network/history_split.npz")
accs_nn = data["accs"]
data = np.load("neural_network/history_large_split.npz")
accs_nn_large = data["accs"]
data = np.load("convolutional_neural_network/history_split.npz")
accs_cnn = data["accs"]

fig, ax = plot_accuracy(accs_nn, accs_nn_large, accs_cnn)
ax.set_title("Model comparison, boxplot, split dataset")
plt.savefig("../results/models_boxplot_split.png")