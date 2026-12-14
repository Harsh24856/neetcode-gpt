import numpy as np
from numpy.typing import NDArray


class Solution:
    def sigmoid(self,z:float)->float:
        return 1/(1+np.exp(-z))
        pass
    def relu(self,z:float)->float:
        return np.maximum(0,z)
        pass

    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        z1=np.dot(x,w)
        z=z1+b
        
        if activation=="sigmoid":
            ans=self.sigmoid(z)
        else:
            ans=self.relu(z)

        return np.round(ans,5)
        pass
