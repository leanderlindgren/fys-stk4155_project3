# fys-stk4155_project3

## Usage

To run a Python file with name ``filename.py``, navigate to the directory containing the file and run in command line

```sh
python filename.py
```

None of the Python files in this project take command line arguments.

### Training the models

These Python scripts were used for training the models and obtaining results, which are written to the directory in which the script is located.

These files were run using CUDA, and have not been tested and can not be expected to work without CUDA.

Files with code for $\ell^1$ parameter selection:

```
/models/convolutional_neural_network/find_graded_l1_penalty.py
/models/convolutional_neural_network/find_ungraded_l1_penalty.py
/models/logistic_regression/find_graded_l1_penalty.py
/models/logistic_regression/find_ungraded_l1_penalty.py
/models/neural_network/find_graded_l1_penalty.py
/models/neural_network/find_ungraded_l1_penalty.py
```

Files with code for model evaluation:

```
/models/convolutional_neural_network/evaluate_model.py
/models/logistic_regression/evaluate_model.py
/models/neural_network/evaluate_model_large.py
/models/neural_network/evaluate_model.py
```

### Plotting results

These Python scripts were used for plotting results, with the plots being written to ``/results``.

```
/models/plot_cm.py
/models/plot_curves.py
/models/plot_penalty_curves.py
/models/plot_whiskers.py
```

## Built with

- Python

## Acknowledgements

- [NumPy](https://github.com/numpy/numpy)
- [scikit-learn](https://scikit-learn.org/)
- [Matplotlib](https://github.com/matplotlib/matplotlib)
- [PyTorch](https://pytorch.org/)

## Authors

- Leander Lindgren - lmlindgr@uio.no
- Erica Siekman - ericasie@uio.no
- Jenny Lillebostad - jennlil@uio.no
