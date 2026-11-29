# Block 0: Python 最小集（为写 PyTorch 做准备，约 1 小时）
#
# 用法：
#   - VS Code / PyCharm：按 "# %%" 分块运行（Run Cell）
#   - Colab：把每一块粘到一个 cell 里运行
#
# 每块的规则：
#   1. 先读代码，在 "# 预测:" 后面写下你认为的输出
#   2. 再运行，对答案。猜错的地方就是要学的地方
#   3. TODO 练习：写完后运行，assert 不报错就算通过


# %% [1] 变量、类型、除法
# C++ 对照：Python 变量不声明类型，类型跟着值走。
a = 7
b = 2
print(a / b)     # 预测:
print(a // b)    # 预测:
print(a % b)     # 预测:
print(a ** b)    # 预测:
print(type(a), type(a / b))  # 预测:
# 要点：/ 永远得到 float；// 是整除（向下取整）。PyTorch 里规则相同。

x = None         # 相当于 nullptr，表示“没有值”
print(x is None) # 预测:


# %% [2] list 与索引
nums = [10, 20, 30, 40, 50]
print(len(nums))  # 预测:
print(nums[0])    # 预测:
print(nums[-1])   # 预测:   负索引：从末尾往前数，-1 是最后一个
print(nums[-2])   # 预测:
nums.append(60)
print(nums)       # 预测:


# %% [3] 切片 [start:stop:step]  ——最重要，tensor 的切片规则完全一样
# 规则：左闭右开；省略 start = 从头开始；省略 stop = 到末尾；step 默认是 1
nums = [0, 1, 2, 3, 4, 5, 6, 7]
print(nums[2:5])   # 预测:
print(nums[:3])    # 预测:
print(nums[5:])    # 预测:
print(nums[-3:])   # 预测:
print(nums[::2])   # 预测:
print(nums[1::2])  # 预测:
print(nums[::-1])  # 预测:   注意：list 可以用负步长，torch tensor 不行（要用 flip）
print(nums[:])     # 预测:

# TODO 练习 3：每个答案只用一个切片表达式，比如 nums[...]
ans_a = nums[:4]  # 前 4 个元素        -> [0, 1, 2, 3]
ans_b = nums[1:7]  # 去掉第一个和最后一个 -> [1, 2, 3, 4, 5, 6]
ans_c = nums[1::2]  # 所有奇数           -> [1, 3, 5, 7]
assert ans_a == [0, 1, 2, 3]
assert ans_b == [1, 2, 3, 4, 5, 6]
assert ans_c == [1, 3, 5, 7]
print("练习 3 通过")


# %% [4] tuple 与解包
shape = (2, 3, 4)        # tuple：不能修改的 list。x.shape 就是一个类似 tuple 的东西
B, N, D = shape          # 解包：一次拆成三个变量
print(B, N, D)           # 预测:
first, *rest = shape     # *rest 收走剩下的所有元素
print(first, rest)       # 预测:

a, b = 1, 2
a, b = b, a              # 交换，不需要临时变量
print(a, b)              # 预测:
print(len(shape), shape[-1])  # 预测:

one = (5,)               # 只有一个元素的 tuple 必须带逗号。tensor 的 shape (4,) 就是这个意思
print(type(one), type((5)))   # 预测:


# %% [5] for / range / enumerate / zip / if
# range(n) 就是 0..n-1，和 torch.arange 的规则一样（左闭右开）
print(list(range(5)))         # 预测:
print(list(range(2, 10, 3)))  # 预测:

for i in range(3):            # 缩进就相当于 C++ 的 {}
    print(i)

names = ["q", "k", "v"]
for i, name in enumerate(names):   # 同时拿到下标和值
    print(i, name)                 # 预测:

dims = [64, 128, 256]
for name, d in zip(names, dims):   # 两个列表并排走
    print(name, d)                 # 预测:

n = 5
if n > 3:
    print("big")
elif n > 1:
    print("mid")
else:
    print("small")                 # 预测:


# %% [6] 列表推导式 + 三元表达式
sq = [i * i for i in range(5)]
print(sq)    # 预测:
even = [i for i in range(10) if i % 2 == 0]
print(even)  # 预测:

grid = [[i + j for j in range(4)] for i in range(3)]
print(grid)  # 预测:   这就是上次讲的 arange(3)[:, None] + arange(4)，只不过用循环写

# 三元表达式：  值1 if 条件 else 值2    （相当于 C++ 的 cond ? 值1 : 值2）
print("pos" if n > 0 else "neg")  # 预测:

# TODO 练习 6：用一行嵌套推导式生成 3x3 单位矩阵（list of list）
eye = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
assert eye == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
print("练习 6 通过")


# %% [7] 函数：默认参数、关键字参数、返回多个值
def scale(x, factor=2):
    return x * factor

print(scale(3))            # 预测:
print(scale(3, 10))        # 预测:
print(scale(3, factor=5))  # 预测:   关键字参数。torch 里到处都是：x.sum(dim=1, keepdim=True)

def min_max(xs):
    return min(xs), max(xs)    # 返回多个值，其实是返回一个 tuple

lo, hi = min_max([3, 1, 4, 1, 5])
print(lo, hi)  # 预测:

# TODO 练习 7：写 normalize(xs, eps=1e-6)，返回一个新 list，每个元素是 x / (sum(xs) + eps)
def normalize(xs, eps=1e-6):
    pass

out = normalize([1, 1, 2])
assert abs(sum(out) - 1) < 1e-4
print("练习 7 通过")


# %% [8] 引用语义：赋值不拷贝
a = [1, 2, 3]
b = a           # 不是拷贝！a 和 b 指向同一个对象（像 C++ 的引用）
b[0] = 99
print(a)        # 预测:

c = a.copy()    # 真正的拷贝
c[0] = -1
print(a)        # 预测:
print(a is b, a is c)  # 预测:   is 判断是不是同一个对象

d = a[:]        # list 的切片会拷贝
d[1] = 0
print(a)        # 预测:
# 注意：tensor 的切片“不”拷贝，和原 tensor 共享内存！
# 这是 list 和 tensor 最大的区别之一，Day 1 Block 4 会再遇到。


# %% [9] class、继承、__call__  ——理解 nn.Module 的基础
class Counter:
    def __init__(self, start=0):   # 构造函数。self 就是 C++ 的 this，但必须显式写出来
        self.count = start         # 成员变量直接用 self.xxx = ... 创建
    def step(self, k=1):
        self.count += k
        return self.count

c = Counter(10)
print(c.step(), c.step(5))  # 预测:


class Base:
    def __init__(self):
        self.ready = True
    def __call__(self, x):          # 让对象可以像函数一样调用：obj(x)
        return self.forward(x)

class Double(Base):                 # 继承 Base
    def __init__(self):
        super().__init__()          # 先调用父类构造函数。nn.Module 的子类必须写这一行
        self.factor = 2
    def forward(self, x):
        return x * self.factor

m = Double()
print(m.ready, m(21))  # 预测:
# 这就是 nn.Module 的工作方式：你只写 forward，调用 model(x) 时，
# 父类的 __call__ 会帮你调用 forward。

# TODO 练习 9：写 class AddBias(Base)
#   __init__(self, bias)：记得先调用父类构造函数，再存下 bias
#   forward(self, x)：返回 x + bias
class AddBias(Base):
    def __init__(self, bias):
        super().__init__()
        self.bias = bias
    def forward(self,x):
        return x+self.bias
    

assert AddBias(3)(4) == 7
print("练习 9 通过")


# %% [10] f-string、assert、import
B, N, D = 2, 16, 64
print(f"shape = ({B}, {N}, {D}), total = {B * N * D}")  # 预测:
assert B * N * D == 2048, "大小不对"   # 条件为 False 时报错，并打印后面的信息

# 写 PyTorch 时固定的三行 import：
import torch
import torch.nn as nn
import torch.nn.functional as F

print(torch.__version__)
x = torch.arange(6)
print(x, x.shape)  # 预测:   （提前看一眼，Block 1 正式学）         