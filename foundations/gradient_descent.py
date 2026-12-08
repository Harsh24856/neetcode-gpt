import sympy as sp
import numpy as np
class Solution:
    def func(self,x:int)->int:
        return x**2
    
    def derivative(self,x:int)->int:
        return 2*x

    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        x=init
        for i in range(iterations):
            x = x - learning_rate * self.derivative(x)
        return np.round(x,5)
        pass
