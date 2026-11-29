import matplotlib.pyplot as plt
from scipy.stats import t
import numpy as np

epochs = np.arange(1, 1001)

tol = 1e-3

C_CNN = "#0011FF"
C_NN = "#025A00"
C_NN_L = "#FF4800"
C_LOGREG = "#EE8700"

def forward(x):
    return -np.log(1 - x + tol)

def inverse(x):
    return 1 + tol - np.exp(-x)

def confint(x):
    SE = x.std(axis=0)
    x_mean = x.mean(axis=0)
    return x_mean - 1.96*SE, x_mean + 1.96*SE

fig, ax = plt.subplots()

data = np.load("logistic_regression/history_full.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Logistic Regression", c=C_LOGREG)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_LOGREG + "55")

data = np.load("neural_network/history_full.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Neural Network", c=C_NN)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_NN + "55")

data = np.load("neural_network/history_large_full.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Large Neural Network", c=C_NN_L)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_NN_L + "55")

data = np.load("convolutional_neural_network/history_full.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Convolutional Neural Network", c=C_CNN)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_CNN + "55")

ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_title(r"Model comparison with $95\%$ confidence interval, full dataset")
plt.legend()
plt.savefig("../results/model_comparison_full.png")

fig, ax = plt.subplots()

data = np.load("logistic_regression/history_split.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Logistic Regression", c=C_LOGREG)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_LOGREG + "55")

data = np.load("neural_network/history_split.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Neural Network", c=C_NN)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_NN + "55")

data = np.load("neural_network/history_large_split.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Large Neural Network", c=C_NN_L)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_NN_L + "55")

data = np.load("convolutional_neural_network/history_split.npz")
accs = data["accs"]

ax.plot(epochs, accs.mean(axis=0), label=f"Convolutional Neural Network", c=C_CNN)
low, high = confint(accs)
ax.fill_between(epochs, low, high, color=C_CNN + "55")

ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_title(r"Model comparison with $95\%$ confidence interval, split dataset")
plt.legend()
plt.savefig("../results/model_comparison_split.png")