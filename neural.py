#!/usr/bin/env python3
"""neural - Neural network from scratch (MLP, backprop, XOR/MNIST-like demos)."""

import sys, json, math, random

class Matrix:
    def __init__(self, rows, cols, data=None):
        self.rows = rows; self.cols = cols
        self.data = data or [[0]*cols for _ in range(rows)]

    @staticmethod
    def random(rows, cols, scale=1.0):
        m = Matrix(rows, cols)
        m.data = [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]
        return m

    def __mul__(self, other):
        assert self.cols == other.rows
        r = Matrix(self.rows, other.cols)
        for i in range(self.rows):
            for j in range(other.cols):
                r.data[i][j] = sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
        return r

    def add(self, other):
        r = Matrix(self.rows, self.cols)
        for i in range(self.rows):
            for j in range(self.cols):
                r.data[i][j] = self.data[i][j] + other.data[i][j]
        return r

    def apply(self, fn):
        r = Matrix(self.rows, self.cols)
        for i in range(self.rows):
            for j in range(self.cols):
                r.data[i][j] = fn(self.data[i][j])
        return r

    @staticmethod
    def from_list(lst):
        m = Matrix(len(lst), 1)
        for i, v in enumerate(lst): m.data[i][0] = v
        return m

    def to_list(self):
        return [self.data[i][0] for i in range(self.rows)]

    def T(self):
        r = Matrix(self.cols, self.rows)
        for i in range(self.rows):
            for j in range(self.cols):
                r.data[j][i] = self.data[i][j]
        return r

    def hadamard(self, other):
        r = Matrix(self.rows, self.cols)
        for i in range(self.rows):
            for j in range(self.cols):
                r.data[i][j] = self.data[i][j] * other.data[i][j]
        return r

    def scale(self, s):
        return self.apply(lambda x: x * s)

    def sub(self, other):
        return self.add(other.scale(-1))

def sigmoid(x): return 1 / (1 + math.exp(-max(-500, min(500, x))))
def sigmoid_deriv(x): return x * (1 - x)
def relu(x): return max(0, x)
def relu_deriv(x): return 1.0 if x > 0 else 0.0

class NeuralNetwork:
    def __init__(self, layers, lr=0.1, activation='sigmoid'):
        self.lr = lr
        if activation == 'sigmoid':
            self.act = sigmoid; self.act_d = sigmoid_deriv
        else:
            self.act = relu; self.act_d = relu_deriv
        self.weights = []
        self.biases = []
        for i in range(len(layers) - 1):
            scale = math.sqrt(2.0 / layers[i])
            self.weights.append(Matrix.random(layers[i+1], layers[i], scale))
            self.biases.append(Matrix.random(layers[i+1], 1, 0.1))

    def forward(self, inputs):
        a = Matrix.from_list(inputs)
        activations = [a]
        for w, b in zip(self.weights, self.biases):
            z = (w * a).add(b)
            a = z.apply(self.act)
            activations.append(a)
        return activations

    def train(self, inputs, targets):
        activations = self.forward(inputs)
        target = Matrix.from_list(targets)
        error = target.sub(activations[-1])
        for i in range(len(self.weights) - 1, -1, -1):
            gradient = activations[i+1].apply(self.act_d)
            gradient = gradient.hadamard(error).scale(self.lr)
            delta = gradient * activations[i].T()
            self.weights[i] = self.weights[i].add(delta)
            self.biases[i] = self.biases[i].add(gradient)
            error = self.weights[i].T() * error
        return sum(e**2 for e in activations[-1].sub(target).to_list())

    def predict(self, inputs):
        return self.forward(inputs)[-1].to_list()

def cmd_xor(args):
    epochs = int(args[0]) if args else 5000
    nn = NeuralNetwork([2, 4, 1], lr=0.5)
    data = [([0,0],[0]), ([0,1],[1]), ([1,0],[1]), ([1,1],[0])]
    for epoch in range(epochs):
        loss = sum(nn.train(x, y) for x, y in data) / 4
        if epoch % (epochs // 5) == 0:
            print(f"  Epoch {epoch:5d}: loss={loss:.6f}")
    print(f"\nResults after {epochs} epochs:")
    for x, y in data:
        pred = nn.predict(x)[0]
        print(f"  {x} → {pred:.4f} (expected {y[0]})")

def cmd_train(args):
    """Train on custom data: layers lr epochs datafile."""
    layers = [int(x) for x in args[0].split(',')]
    lr = float(args[1]) if len(args) > 1 else 0.1
    epochs = int(args[2]) if len(args) > 2 else 1000
    nn = NeuralNetwork(layers, lr)
    if len(args) > 3:
        with open(args[3]) as f:
            data = json.load(f)  # [{"input": [], "output": []}, ...]
    else:
        print("Need data file (JSON: [{input:[], output:[]}, ...])")
        return
    for epoch in range(epochs):
        loss = sum(nn.train(d['input'], d['output']) for d in data) / len(data)
        if epoch % (epochs // 10) == 0:
            print(f"  Epoch {epoch}: loss={loss:.6f}")
    print("Training complete")

def cmd_demo(args):
    print("=== XOR Problem ===")
    cmd_xor(['3000'])
    print("\n=== AND Gate ===")
    nn = NeuralNetwork([2, 2, 1], lr=0.5)
    data = [([0,0],[0]), ([0,1],[0]), ([1,0],[0]), ([1,1],[1])]
    for _ in range(2000):
        for x, y in data: nn.train(x, y)
    for x, y in data:
        print(f"  {x} → {nn.predict(x)[0]:.4f} (expected {y[0]})")

CMDS = {
    'xor': (cmd_xor, '[EPOCHS] — train XOR (default 5000)'),
    'train': (cmd_train, 'LAYERS LR EPOCHS DATAFILE — custom training'),
    'demo': (cmd_demo, '— XOR + AND gate demos'),
}

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print("Usage: neural <command> [args...]")
        for n, (_, d) in sorted(CMDS.items()):
            print(f"  {n:8s} {d}")
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd not in CMDS: print(f"Unknown: {cmd}", file=sys.stderr); sys.exit(1)
    CMDS[cmd][0](sys.argv[2:])

if __name__ == '__main__':
    main()
