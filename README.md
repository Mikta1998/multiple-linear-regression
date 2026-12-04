# Multiple Linear Regression

I built a multiple linear regression model in pure Python to understand how gradient descent learns one coefficient per feature and an intercept. The model uses Python lists and loops for all calculations, without NumPy or scikit-learn. Matplotlib is used for visualization.

## How it works

1. Start with random values for the coefficients and intercept.
2. Predict each target by multiplying each feature by its coefficient, summing the products, and adding the intercept.
3. Measure the prediction error using mean squared error (MSE).
4. Calculate the gradients across all training samples and update the coefficients and intercept using batch gradient descent.

The notebook trains on 10 samples with two features each. It runs 100 gradient descent updates with a learning rate of `0.01`.

## Install requirements

```bash
pip install -r requirements.txt
```

Open the `.ipynb` file and select **Run All**. Keep `functions.py` in the same folder as the notebook.

## Output

- The notebook prints the two coefficients, the intercept, and the training MSE for each iteration.
- A 3D plot shows the observed target values and the model's prediction surfaces at selected training iterations.

The MSE is calculated on the training samples. Since the coefficients and intercept are initialized randomly, the exact results can vary between runs.

## Project files

- [`functions.py`](functions.py) calculates the MSE, computes the gradients, and updates the model parameters.