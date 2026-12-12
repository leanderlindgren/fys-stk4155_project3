import numpy as np
import matplotlib.pyplot as plt

def penalty_grade(lam: float, epoch: int, num_epochs: int):
    k = 6
    x = (epoch/num_epochs)**(1/k)
    return lam*(1 - (1/(1 + ((1-x)/(x))**k)))

x = np.linspace(0, 100, 101)
y = penalty_grade(1, x, 101)

plt.plot(np.linspace(0, 1, 101), y)
plt.show()