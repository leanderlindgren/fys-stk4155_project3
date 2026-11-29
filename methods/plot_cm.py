import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

data = np.load("logistic_regression/history_full.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Logistic Regression Model, Full Data")
plt.savefig("../results/confusion_matrix_logreg_full.png", dpi=300)

data = np.load("neural_network/history_full.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Neural Network, Full Data")
plt.savefig("../results/confusion_matrix_nn_full.png", dpi=300)

data = np.load("neural_network/history_large_full.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Large Neural Network, Full Data")
plt.savefig("../results/confusion_matrix_nn_large_full.png", dpi=300)

data = np.load("convolutional_neural_network/history_full.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Convolutional Neural Network, Full Data")
plt.savefig("../results/confusion_matrix_cnn_full.png", dpi=300)

data = np.load("logistic_regression/history_split.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Logistic Regression Model, Split Data")
plt.savefig("../results/confusion_matrix_logreg_split.png", dpi=300)

data = np.load("neural_network/history_split.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Neural Network, Split Data")
plt.savefig("../results/confusion_matrix_nn_split.png", dpi=300)

data = np.load("neural_network/history_large_split.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Large Neural Network, Split Data")
plt.savefig("../results/confusion_matrix_nn_large_split.png", dpi=300)

data = np.load("convolutional_neural_network/history_split.npz")
accs = data["accs"]
cms = data["cms"]

best_acc = np.argmax(accs.mean(axis=0))

cm = cms[:, best_acc].mean(axis=0)

disp = ConfusionMatrixDisplay(confusion_matrix=cm.astype(int), display_labels=["O", "Draw", "X"])
disp.plot(cmap="Blues")

plt.title("Confusion Matrix of Convolutional Neural Network, Split Data")
plt.savefig("../results/confusion_matrix_cnn_split.png", dpi=300)