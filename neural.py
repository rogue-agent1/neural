#!/usr/bin/env python3
"""Neural network with backpropagation."""
import sys, math, random
random.seed(42)
def sigmoid(x): return 1/(1+math.exp(-max(-500,min(500,x))))
def dsigmoid(x): return x*(1-x)
class NN:
    def __init__(self,*layers):
        self.w=[[[random.gauss(0,1) for _ in range(layers[i])] for _ in range(layers[i+1])] for i in range(len(layers)-1)]
        self.b=[[random.gauss(0,1) for _ in range(layers[i+1])] for i in range(len(layers)-1)]
    def forward(self,x):
        self.a=[x]
        for w,b in zip(self.w,self.b):
            x=[sigmoid(sum(x[j]*w[i][j] for j in range(len(x)))+b[i]) for i in range(len(w))]
            self.a.append(x)
        return x
    def train(self,x,y,lr=0.5):
        out=self.forward(x)
        delta=[(o-t)*dsigmoid(o) for o,t in zip(out,y)]
        for l in range(len(self.w)-1,-1,-1):
            new_delta=[0]*len(self.a[l])
            for i in range(len(self.w[l])):
                for j in range(len(self.w[l][i])):
                    new_delta[j]+=self.w[l][i][j]*delta[i]
                    self.w[l][i][j]-=lr*delta[i]*self.a[l][j]
                self.b[l][i]-=lr*delta[i]
            delta=[d*dsigmoid(a) for d,a in zip(new_delta,self.a[l])]
        return sum((o-t)**2 for o,t in zip(out,y))
# XOR demo
nn=NN(2,4,1)
data=[([0,0],[0]),([0,1],[1]),([1,0],[1]),([1,1],[0])]
for epoch in range(5000):
    loss=sum(nn.train(x,y) for x,y in data)
    if epoch%1000==0: print(f"Epoch {epoch}: loss={loss:.4f}")
print("\nResults:")
for x,y in data: print(f"  {x} → {nn.forward(x)[0]:.4f} (expected {y[0]})")
