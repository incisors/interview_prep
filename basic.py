# Python basics for PyTorch

# Variables, types, division
a = 7
b = 2
print(a / b)     # / always returns float
print(a // b)    # floor division
print(a % b)
print(a ** b)
print(type(a), type(a / b))

x = None
print(x is None)


# Lists and indexing
nums = [10, 20, 30, 40, 50]
print(len(nums))
print(nums[0])
print(nums[-1])
print(nums[-2])
nums.append(60)
print(nums)


# Slicing [start:stop:step], half-open; same rules for tensors
nums = [0, 1, 2, 3, 4, 5, 6, 7]
print(nums[2:5])
print(nums[:3])
print(nums[5:])
print(nums[-3:])
print(nums[::2])
print(nums[1::2])
print(nums[::-1])  # negative step works on lists, not tensors (use flip)
print(nums[:])

ans_a = nums[:4]
ans_b = nums[1:7]
ans_c = nums[1::2]
assert ans_a == [0, 1, 2, 3]
assert ans_b == [1, 2, 3, 4, 5, 6]
assert ans_c == [1, 3, 5, 7]
print("Exercise 3 passed")


# Tuples and unpacking
shape = (2, 3, 4)
B, N, D = shape
print(B, N, D)
first, *rest = shape
print(first, rest)

a, b = 1, 2
a, b = b, a
print(a, b)
print(len(shape), shape[-1])

one = (5,)  # single-element tuple needs a trailing comma
print(type(one), type((5)))


# for / range / enumerate / zip / if
print(list(range(5)))
print(list(range(2, 10, 3)))

for i in range(3):
    print(i)

names = ["q", "k", "v"]
for i, name in enumerate(names):
    print(i, name)

dims = [64, 128, 256]
for name, d in zip(names, dims):
    print(name, d)

n = 5
if n > 3:
    print("big")
elif n > 1:
    print("mid")
else:
    print("small")


# List comprehensions and ternary
sq = [i * i for i in range(5)]
print(sq)
even = [i for i in range(10) if i % 2 == 0]
print(even)

grid = [[i + j for j in range(4)] for i in range(3)]
print(grid)

print("pos" if n > 0 else "neg")

eye = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
assert eye == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
print("Exercise 6 passed")


# Functions: default args, keyword args, multiple returns
def scale(x, factor=2):
    return x * factor

print(scale(3))
print(scale(3, 10))
print(scale(3, factor=5))

def min_max(xs):
    return min(xs), max(xs)

lo, hi = min_max([3, 1, 4, 1, 5])
print(lo, hi)

# Return a new list where each element is x / (sum(xs) + eps)
def normalize(xs, eps=1e-6):
    pass

out = normalize([1, 1, 2])
assert abs(sum(out) - 1) < 1e-4
print("Exercise 7 passed")


# Reference semantics: assignment does not copy
a = [1, 2, 3]
b = a
b[0] = 99
print(a)

c = a.copy()
c[0] = -1
print(a)
print(a is b, a is c)

d = a[:]  # list slicing copies; tensor slicing shares memory
d[1] = 0
print(a)


# Classes, inheritance, __call__ (how nn.Module works)
class Counter:
    def __init__(self, start=0):
        self.count = start
    def step(self, k=1):
        self.count += k
        return self.count

c = Counter(10)
print(c.step(), c.step(5))


class Base:
    def __init__(self):
        self.ready = True
    def __call__(self, x):
        return self.forward(x)

class Double(Base):
    def __init__(self):
        super().__init__()
        self.factor = 2
    def forward(self, x):
        return x * self.factor

m = Double()
print(m.ready, m(21))

class AddBias(Base):
    def __init__(self, bias):
        super().__init__()
        self.bias = bias
    def forward(self,x):
        return x+self.bias


assert AddBias(3)(4) == 7
print("Exercise 9 passed")


# f-strings, assert, import
B, N, D = 2, 16, 64
print(f"shape = ({B}, {N}, {D}), total = {B * N * D}")
assert B * N * D == 2048, "wrong size"

import torch
import torch.nn as nn
import torch.nn.functional as F

print(torch.__version__)
x = torch.arange(6)
print(x, x.shape)
