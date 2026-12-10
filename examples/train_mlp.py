from micrograd.engine import Value
from micrograd.nn import Neuron
from micrograd.nn import Layer
from micrograd.nn import MLP

n = MLP(4, [4, 4, 1])
# n(x)

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

ys = [1.0, -1.0, -1.0, 1.0]
ypred = [n(x) for x in xs]


for k in range(10):
#forward pass
    ypred = [n(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    #backward pass
    for p in n.parameters():
        p.grad = 0.0
    loss.backward()
    #update function
    for p in n.parameters():
        p.data += -0.05 * p.grad
    print(k, loss.data)

print(ypred)