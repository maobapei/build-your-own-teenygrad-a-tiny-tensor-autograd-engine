"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    prod = 1
    if not shape: return 1
    for num in shape:
        prod *= num
    return prod

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    index_values = list(enumerate(values))
    sorted_values = sorted(index_values , key=lambda x: x[1])
    result = []
    for i in range(len(sorted_values)):
        result.append(sorted_values[i][0])
    return result

# Step 3 - make_op_enums
from enum import Enum, auto
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    # phép toán một ngôi: nhận 1 tensor, biến dổi từng 
    class UnaryOps(Enum):
        NEG = auto() # đổi dấu x -> -x
        RELU = auto() # hàm kích hoạt Relu: max(0, x)
        LOG = auto() # logarit tự nhiên (ln(x))
        EXP = auto() # hàm mũ cơ số e (e^x)
        SQRT = auto() # căn bậc 2
        SIGMOID = auto() # 1 / (1 + (e^(-x)))
    # phép toán 2 ngôi: nhận 2 tensor cùng or khác kích thước
    class BinaryOps(Enum):
        ADD = auto() # cộng
        SUB = auto() # trừ
        MUL = auto() # nhân
        DIV = auto() # chia
        CMPLT = auto() # so sánh return True False
        MAX = auto() # max(a, b) từng cặp
    # thu gọn chiều theo trục chỉ định
    class ReduceOps(Enum):
        SUM = auto() # tổng theo trục
        MAX = auto() # max theo trục
    # biến dổi không gian
    class MovementOps(Enum):
        RESHAPE = auto() # đỏi kích thước từ (2,3) -> (6,)
        EXPAND = auto() # kéo một kích thước độ dài 1 thành kích thước lớn hơn cho broadcast
        PERMUTE = auto() # tráo đổi thứ tự các trục
    
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        if isinstance(np_array, np.ndarray):
            self._np = np_array
        else:
            self._np = np.array(np_array)
        
        self.shape = self._np.shape
        self.dtype = self._np.dtype

    def tolist(self):
        return self._np.tolist()

    def __repr__(self):
        return f'LazzyBuffer shape = {self.shape} dtype = {self.dtype}'

# Step 5 - lazybuffer_const
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
    arr = np.full(shape, value, dtype=np.float32)
    return LazyBuffer(arr)
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.default_rng(seed)
    arr = rng.random(shape, dtype=np.float32)
    return LazyBuffer(arr)

# Step 7 - lazybuffer_unary_e
UnaryOps, _, _, _ = make_op_enums()
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    # lấy ra class unaryOps từ hàm make_op_enums đã định nghĩa 
    data = self._np
    # ánh xạ từng phép toán tương ứng từ hàm numpy
    if op == UnaryOps.NEG:
        res = -data
    elif op == UnaryOps.RELU:
        res = np.maximum(0, data)
    elif op == UnaryOps.LOG:
        res = np.log(data)
    elif op == UnaryOps.EXP:
        res = np.exp(data)
    elif op == UnaryOps.SQRT:
        res = np.sqrt(data)
    elif op == UnaryOps.SIGMOID:
        res = 1 / (1 + np.exp(-data))
    else:
        raise ValueError(f"Unsupported unary op: {op}")
    
    return LazyBuffer(res)
LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
_, BinaryOps, _, _ = make_op_enums()
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    x = self._np
    y = other._np

    if op == BinaryOps.ADD:
        res = x+y
    elif op == BinaryOps.SUB:
        res = x-y
    elif op == BinaryOps.MUL:
        res = x*y 
    elif op == BinaryOps.DIV:
        res = x/y 
    elif op == BinaryOps.CMPLT:
        res = (x < y).astype(np.float32)
    elif op == BinaryOps.MAX:
        res = np.maximum(x, y)
    else:
        raise ValueError(f"Unsupported binary op: {op}")
    
    return LazyBuffer(res)

# Step 9 - lazybuffer_r
_, _, ReduceOps, _ = make_op_enums()
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    data = self._np

    if op == ReduceOps.SUM:
        res = np.sum(data, axis=axis, keepdims = True)
    elif op == ReduceOps.MAX:
        res = np.max(data, axis=axis, keepdims = True)
    else:
        raise ValueError(f"Unsupported reduce op: {op}")
    return LazyBuffer(res)
LazyBuffer.r=r

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    reshaped_data = self._np.reshape(new_shape)
    return LazyBuffer(reshaped_data)
LazyBuffer.reshape = reshape

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    expanded_data = np.broadcast_to(self._np, new_shape)
    return LazyBuffer(expanded_data)
LazyBuffer.expand = expand

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    permuted_data = np.transpose(self._np, axes = order)
    return LazyBuffer(permuted_data)
LazyBuffer.permute = permute

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # 1. Ghi nhận trực tiếp cờ requires_grad của từng tensor (giữ nguyên True, False, hoặc None)
        self.needs_input_grad = [t.requires_grad for t in tensors]
        
        # 2. Xử lý 3 trạng thái: True > None > False
        if any(x is True for x in self.needs_input_grad):
            self.requires_grad = True
        elif any(x is None for x in self.needs_input_grad):
            self.requires_grad = None
        else:
            self.requires_grad = False

        # 3. CHỈ tạo thuộc tính parents khi gradient thực sự truyền qua (True)
        # Không tạo nhánh else để hasattr(f, 'parents') trả về False khi không cần grad
        if self.requires_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *arg, **kwargs):
        raise NotImplementedError
    def backward(self, *arg, **kwargs):
        raise NotImplementedError
    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    # Chuẩn bị ghi chép lý lịch các tensor.
    ctx = cls(*tensors)
    # Bóc lõi dữ liệu thô lazydata để thực hiện phép toán thực tế.
    ret = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
    # Đóng gói kết quả thô thành Tensor mới và kế thừa cờ đạo hàm.
    out = Tensor(ret, requires_grad = ctx.requires_grad)
    # Móc sợi dây liên kết ngược để lưu lại nguồn gốc phục vụ backward.
    if ctx.requires_grad:
        out._ctx = ctx
    return out

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
import numpy as np
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return x.e(UnaryOps.NEG)

    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return grad_output.e(UnaryOps.NEG)

# Step 17 - Relu
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        self.ret = x.e(UnaryOps.RELU)
        return self.ret

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        zero = const(0.0, self.ret.shape)
        mask = lazybuffer_binary_e(zero, BinaryOps.CMPLT, self.ret)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, mask)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        # lưu lại x ban đầu
        self.x = x
        return x.e(UnaryOps.LOG)
    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        self.ret = x.e(UnaryOps.EXP)
        return self.ret

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.ret)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        self.ret = x.e(UnaryOps.SQRT)
        return self.ret
    def backward(self, grad_output):
        two = const(2.0, self.ret.shape)
        derivative_y = lazybuffer_binary_e(two, BinaryOps.MUL, self.ret)
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, derivative_y)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        self.ret = x.e(UnaryOps.SIGMOID)
        return self.ret
    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        one = const(1.0, self.ret.shape)
        one_minus_y = lazybuffer_binary_e(one, BinaryOps.SUB, self.ret)
        local_grad = lazybuffer_binary_e(self.ret, BinaryOps.MUL, one_minus_y)
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, local_grad)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        return lazybuffer_binary_e(x, BinaryOps.ADD, y)

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        return lazybuffer_binary_e(x, BinaryOps.SUB, y)

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        grad_x = grad_output if self.needs_input_grad[0] else None
        grad_y = grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, BinaryOps.MUL, y)

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        grad_x = lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.y) if self.needs_input_grad[0] else None
        grad_y = lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.x) if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, BinaryOps.DIV, y)

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        grad_x = lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.y) if self.needs_input_grad[0] else None
        self_y = lazybuffer_binary_e(self.y, BinaryOps.MUL, self.y)
        local_grad = lazybuffer_binary_e(self.x, BinaryOps.DIV, self_y)
        grad_y = lazybuffer_binary_e(grad_output.e(UnaryOps.NEG), BinaryOps.MUL, local_grad) if self.needs_input_grad[1] else None
        return grad_x, grad_y

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.input_shape = x.shape
        self.axis = axis
        return x.r(ReduceOps.SUM, axis)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    return grad_output.expand(self.input_shape)

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.x = x
        self.axis = axis

        self.ret = x.r(ReduceOps.MAX, axis)
        return self.ret

# Step 29 - max_function_backward
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    ret_expanded = self.ret.expand(self.x.shape)
    
    # 1. Dùng hàm lazybuffer_binary_e thay vì self.x.e
    x_less_than_ret = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, ret_expanded)
    ret_less_than_x = lazybuffer_binary_e(ret_expanded, BinaryOps.CMPLT, self.x)

    # 2. Cộng 2 mask để tìm các vị trí không bằng nhau
    not_equal = lazybuffer_binary_e(x_less_than_ret, BinaryOps.ADD, ret_less_than_x)
    
    # 3. Đảo ngược lại (1.0 - not_equal) để ra mask_max
    mask_max = lazybuffer_binary_e(const(1.0, self.x.shape), BinaryOps.SUB, not_equal)

    # 4. Đếm số lượng điểm max (dùng .r() là đúng)
    max_count = mask_max.r(ReduceOps.SUM, self.axis)
    
    # 5. Phân bổ gradient bằng lazybuffer_binary_e
    grad_x_divided = lazybuffer_binary_e(grad_output, BinaryOps.DIV, max_count.expand(self.x.shape))
    grad_x = lazybuffer_binary_e(grad_x_divided, BinaryOps.MUL, mask_max)
    
    return grad_x

Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return x.reshape(shape)

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        return grad_output.reshape(self.input_shape)

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    return x.expand(shape)

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    input_shape = ctx.input_shape
    pad_len = len(grad_output.shape) - len(input_shape)
    padded_shape = (1,) * pad_len + input_shape
    axes = []
    for i in range(len(padded_shape)):
        if padded_shape[i] == 1 and grad_output.shape[i] > 1:
            axes.append(i)
    axes_to_sum = tuple(axes)
    if axes_to_sum:
        grad = grad_output.r(ReduceOps.SUM, axes_to_sum)
    else:
        grad = grad_output
    return grad.reshape(input_shape)

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return x.permute(order)
    def backward(ctx, grad_output):
        inv_order = argsort(ctx.order)
        return grad_output.permute(inv_order)
    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(np.array(data, dtype = np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx
    # Khai báo thuộc tính 'data' ở chế độ đọc (đường tắt để gọi t.data)
    @property
    # Hàm chạy khi viết lệnh x = t.data
    def data(self):
        # TODO: return the underlying LazyBuffer
        return self.lazydata
    # Cho phép thuộc tính 'data' ở chế độ ghi đè (để thay ruột mới cho Tensor)    
    @data.setter
    # Hàm chạy khi bạn viết lệnh đọc: x = t.data
    def data(self, value):
        # TODO: replace the underlying LazyBuffer
        self.lazydata = value    
    # Khai báo thuộc tính 'shape' ở chế độ đọc (đường tắt để gọi t.shape)
    @property
    # Hàm chạy khi bạn viết lệnh: t.shape
    def shape(self):
        return self.lazydata.shape
    # Khai báo thuộc tính 'dtype' ở chế độ đọc (đường tắt để gọi t.dtype)
    @property
    def dtype(self):
        return self.lazydata.dtype
    # Khai báo hàm numpy() để người dùng lấy lại mảng số thô khi cần in ấn hoặc kiểm tra
    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    if isinstance(data, LazyBuffer):
        return Tensor(data, requires_grad=requires_grad)
    arr = np.array(data, dtype = np.float32)
    return Tensor(LazyBuffer(arr), requires_grad=requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def zeros_fn(shape):
        return Tensor(LazyBuffer.const(0.0, shape))
    def ones_fn(shape):
        return Tensor(LazyBuffer.const(1.0, shape))
    def full_fn(shape, value):
        return Tensor(LazyBuffer.const(value, shape))
    return (zeros_fn, ones_fn, full_fn)

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    u1 = rand(shape, seed = seed)
    u2 = rand(shape, seed = None if seed is None else seed + 1)
    a1 = np.clip(u1._np, 1e-7, 1.0)
    a2 = u2._np
    z = np.sqrt((-2) * np.log(a1)) * np.cos(2.0 * np.pi * a2)
    return Tensor(LazyBuffer(z.astype(np.float32)), requires_grad = requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    topo = []
    visited = set()

    def build_topo(node):
        if node not in visited:
            visited.add(node)
            if node._ctx is not None and hasattr(node._ctx, 'parents'):
                for parent in node._ctx.parents:
                    build_topo(parent)
            topo.append(node)
    build_topo(tensor)
    return topo

# Step 39 - tensor_backward
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    
    # BƯỚC 1: Gieo mầm đạo hàm cho node gốc
    tensor.grad = Tensor(LazyBuffer(np.ones(tensor.shape, dtype=np.float32)))

    # BƯỚC 2: Xếp hàng từ con cuối cùng ngược về cha gốc
    for t in reversed(build_topological_order(tensor)):
        if t._ctx is None:
            continue

        # BƯỚC 3: Gọi công thức đạo hàm ngược của phép toán đã tạo ra t
        grads = t._ctx.backward(t.grad.lazydata)
        if not isinstance(grads, (tuple, list)):
            grads = (grads,)

        # BƯỚC 4: Chia đạo hàm về cho từng parent (nếu cần)
        for parent, grad in zip(t._ctx.parents, grads):
            if grad is not None and parent.requires_grad:
                if parent.grad is None:
                    parent.grad = Tensor(grad)
                else:
                    parent.grad = Tensor(LazyBuffer(parent.grad.lazydata._np + grad._np))

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply
    return {
        'neg': lambda t: Neg.apply(t),
        'relu': lambda t: Relu.apply(t),
        'log': lambda t: Log.apply(t),
        'exp': lambda t: Exp.apply(t),
        'sqrt': lambda t: Sqrt.apply(t),
        'sigmoid': lambda t: Sigmoid.apply(t),
    }

# Step 41 - broadcasted
def broadcasted(x, y):
    target_shape = np.broadcast_shapes(x.shape, y.shape)

    class Expand(Function):
        forward = expand_function_forward
        backward = expand_function_backward

    if x.shape != target_shape:
        pad = len(target_shape) - len(x.shape)
        if pad > 0:
            x = Reshape.apply(x, shape=(1,) * pad + x.shape)
        x = Expand.apply(x, shape=target_shape)

    if y.shape != target_shape:
        pad = len(target_shape) - len(y.shape)
        if pad > 0:
            y = Reshape.apply(y, shape=(1,) * pad + y.shape)
        y = Expand.apply(y, shape=target_shape)

    return x, y

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def add(self, x):
        a, b = broadcasted(self, x)
        return Add.apply(a,b)
    def sub(self, x):
        a, b = broadcasted(self, x)
        return Sub.apply(a,b)
    def mul(self, x):
        a, b = broadcasted(self, x)
        return Mul.apply(a,b)
    def div(self, x):
        a, b = broadcasted(self, x)
        return Div.apply(a,b)
    
    Tensor.add = Tensor.__add__ = add
    Tensor.sub = Tensor.__sub__ = sub
    Tensor.mul = Tensor.__mul__ = mul
    Tensor.div = Tensor.__truediv__ = div

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    # TODO: return reshape/expand/permute methods that call function_apply on movement Functions
    class Expand(Function):
        forward = expand_function_forward
        backward = expand_function_backward
    perm_fwd, perm_bwd = permute_function_forward_backward()
    class Permute(Function):
        forward = perm_fwd 
        backward = perm_bwd

    return {
        'reshape': lambda self, *args: Reshape.apply(self, shape = args[0] if len(args) == 1 else args),
        'expand': lambda self, *args: Expand.apply(self, shape = args[0] if len(args) == 1 else args),
        'permute': lambda self, *args: Permute.apply(self, order = args[0] if len(args) == 1 else args),
    }

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    def _reduce(self, op, axis=None, keepdim=False):
        ndim = len(self.shape)

        if axis is None:
            axes = tuple(range(ndim))
        elif isinstance(axis, int):
            axes = (axis,)
        else:
            axes = tuple(axis)
        
        axes = tuple(a if a >= 0 else a + ndim for a in axes)

        out = op.apply(self, axis=axes)

        if not keepdim:
            new_shape = tuple(s for i, s in enumerate(self.shape) if i not in axes)
            out = Reshape.apply(out, shape=new_shape)
        return out

    Tensor.sum = lambda self, axis=None, keepdim=False: _reduce(self, Sum, axis, keepdim)
    Tensor.max = lambda self, axis=None, keepdim=False: _reduce(self, Max, axis, keepdim)

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    # Đảm bảo Tensor đã được gắn sum/max và add/sub/mul/div
    if not hasattr(Tensor, 'sum'):
        bind_reduce_tensor_methods()
    if not hasattr(Tensor, 'div'):
        bind_binary_tensor_methods()
    
    out = x.sum(axis=axis, keepdim=keepdim)

    if axis is None:
        count = prod(x.shape)
    else:
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        count = 1
        for a in axes:
            count *= x.shape[a]

    return out/tensor_from_data(float(count))

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    ndim = len(x.shape)
    if ax1<0:
        ax1 += ndim
    if ax2<0:
        ax2 += ndim
    order = list(range(ndim))
    order[ax1], order[ax2] = order[ax2], order[ax1]
    return x.permute(tuple(order))

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    # Đảm bảo Tensor đã có đủ reshape, expand, mul (*), sum
    if not hasattr(Tensor, 'reshape') or not hasattr(Tensor, 'expand'):
        methods = bind_movement_tensor_methods()
        for name, fn in methods.items():
            setattr(Tensor, name, fn)
    if not hasattr(Tensor, 'mul'):
        bind_binary_tensor_methods()
    if not hasattr(Tensor, 'sum'):
        bind_reduce_tensor_methods()
    m, k = a.shape
    _, n = b.shape
    a_3d = a.reshape((m, k, 1)).expand((m, k, n))
    b_3d = b.reshape(1, k, n).expand((m, k, n))
    return (a_3d * b_3d).sum(axis=1)

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    # Đảm bảo Tensor đã gắn đủ các method reduce, binary, unary
    if not hasattr(Tensor, 'max') or not hasattr(Tensor, 'sum'):
        bind_reduce_tensor_methods()
    if not hasattr(Tensor, 'sub') or not hasattr(Tensor, 'div'):
        bind_binary_tensor_methods()
    if not hasattr(Tensor, 'exp'):
        for name, fn in bind_unary_tensor_methods().items():
            setattr(Tensor, name, fn)
    m = x.max(axis=axis, keepdim = True)
    e = (x-m).exp()
    s = e.sum(axis=axis, keepdim = True)
    return e/s

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
    if not hasattr(Tensor, 'max') or not hasattr(Tensor, 'sum'):
        bind_reduce_tensor_methods()
    if not hasattr(Tensor, 'sub'):
        bind_binary_tensor_methods()
    if not hasattr(Tensor, 'exp') or not hasattr(Tensor, 'log'):
        for name, fn in bind_unary_tensor_methods().items():
            setattr(Tensor, name, fn)
    m = x.max(axis=axis, keepdim=True)
    shifted = x - m
    log_sum_exp = shifted.exp().sum(axis=axis, keepdim=True).log()
    res = shifted - log_sum_exp
    return Tensor(LazyBuffer(res.numpy().astype(np.float64)), requires_grad=res.requires_grad, _ctx=res._ctx)

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    if not isinstance(logits, Tensor):
        logits = tensor_from_data(logits)
    # Biến điểm thô thành bảng logit xác suất cho từng hàng
    log_probs = tensor_log_softmax(logits, axis = -1).numpy()
    # Đảm bảo tờ đáp án (labels) là mảng số nguyên để dùng làm chỉ số cột
    labels_arr = np.asarray(labels, dtype=np.int64)
    # Đếm xem có tổng cộng bao nhiêu mẫu (số hàng) trong lô dữ liệu này
    n = log_probs.shape[0]
    # Với từng hàng từ 0 đến n-1, nhặt đúng giá trị nằm ở cột đáp án đúng tương ứng (bỏ qua các cột sai)
    correct_log_probs = log_probs[np.arange(n), labels_arr]
    # Tính trung bình các số vừa nhặt, sau đó thêm dấu '-' để đổi từ số âm thành điểm phạt (loss) dương
    loss_val = float(-np.mean(correct_log_probs))

    return tensor_from_data(loss_val)

# Step 51 - Linear
class Linear:
    # TODO: build randn weight [in,out] and bias [out], call computes x @ W + b
    def __init__(self, in_features, out_features, seed=None):
        # 1. Nếu có truyền seed (seed is not None), tạo bộ sinh số ngẫu nhiên (hoặc set seed)
        #    để đảm bảo kết quả khởi tạo lặp lại được khi chạy test
        rng = np.random.default_rng(seed)
        
        # 2. Tạo mảng dữ liệu trọng số (w_data) theo phân phối chuẩn (randn)
        #    Shape cần có: (in_features, out_features) 
        w_data = rng.standard_normal((in_features, out_features))
        
        # 3. Tạo mảng dữ liệu bias (b_data) theo phân phối chuẩn (randn)
        #    Shape cần có: (out_features,)
        b_data = rng.standard_normal((out_features,))
        
        # 4. Bọc w_data và b_data vào trong class Tensor(...)
        #    Quan trọng: nhớ bật requires_grad=True cho cả hai
        self.weight = Tensor(w_data, requires_grad = True)
        self.bias = Tensor(b_data, requires_grad = True)

    def __call__(self, x):
        # 5. Nhân ma trận giữa đầu vào x và self.weight bằng hàm có sẵn: tensor_matmul_2d(...)
        #    Sau đó cộng thêm self.bias
        return tensor_matmul_2d(x, self.weight) + self.bias

    def parameters(self):
        # 6. Trả về một list chứa các Tensor tham số có thể huấn luyện của tầng này
        return [self.weight, self.bias]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        # 1. Tạo lớp Linear thứ nhất (self.l1) chuyển từ in_features -> hidden
        #    Gợi ý: truyền seed nếu có (vd: seed=seed)
        self.l1 = Linear(in_features, hidden, seed=seed)
        
        # 2. Tạo lớp Linear thứ hai (self.l2) chuyển từ hidden -> out_features
        #    Lưu ý: nếu seed is not None thì nên đổi seed (vd: seed + 1)
        #    để 2 lớp không bị khởi tạo giống hệt nhau nếu cùng kích thước
        self.l2 = Linear(hidden, out_features, seed=None if seed is None else seed+1)

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        # 3. Kiểm tra nếu x chưa phải là Tensor (dùng isinstance(x, Tensor))
        #    thì bọc x vào Tensor bằng hàm tensor_from_data(x) (Step 35)
        if not isinstance(x, Tensor):
            x = tensor_from_data(x)
        # 4. Lấy hàm 'relu' từ bind_unary_tensor_methods() (Step 40)
        #    Gợi ý: bind_unary_tensor_methods() trả về 1 dictionary, lấy key 'relu'
        relu_fn = bind_unary_tensor_methods()['relu']
        
        # 5. Chạy luồng dữ liệu đi xuôi (Forward pass):
        #    Đưa x qua self.l1 -> đưa kết quả qua relu_fn(...) -> đưa tiếp qua self.l2
        h = relu_fn(self.l1(x))
        return self.l2(h)

    def parameters(self):
        # TODO: return combined parameter list of both layers
        # 6. Gom danh sách tham số của CẢ HAI lớp self.l1 và self.l2 thành 1 list duy nhất
        #    (Dùng dấu + để nối 2 list trả về từ .parameters() của mỗi lớp)
        return self.l1.parameters() + self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    # TODO: Update each parameter in place by subtracting lr times its gradient.
    for p in parameters:
        if p is None:
            continue
        p.data = LazyBuffer(p.data._np  - learning_rate * p.grad.data._np)

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for p in parameters:
        p.grad = None

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    # Tạo ra 3 "khuôn mẫu gốc" sạch sẽ (chỉ gồm 0 và 1), mỗi khuôn là 1 bức ảnh 3x3 duỗi thành 9 số
    prototypes = np.array([
        [0, 1, 0, 1, 0, 1, 0, 1, 0],  # Khuôn mẫu của lớp 0
        [1, 1, 1, 0, 1, 0, 1, 1, 1],  # Khuôn mẫu của lớp 1
        [1, 0, 1, 1, 1, 1, 1, 0, 1],  # Khuôn mẫu của lớp 2
    ], dtype=np.float32)              # Lưu dạng số thực 32-bit cho đúng chuẩn của engine

    # Khởi tạo bộ máy bốc thăm ngẫu nhiên có gắn mã số cố định (seed)
    # để mỗi lần chạy lại code đều ra đúng cùng một bộ đề bài giống hệt nhau
    rng = np.random.RandomState(seed)

    # Bốc ngẫu nhiên num_samples con số nguyên trong khoảng {0, 1, 2} (cận trên 3 không được lấy)
    # Đây chính là "tờ đáp án" (nhãn y), ép về kiểu số nguyên 64-bit
    y = rng.randint(0, 3, size=num_samples).astype(np.int64)

    # Sinh một bảng nhiễu ngẫu nhiên có num_samples hàng, mỗi hàng 9 số
    # Nhân với 0.1 để nhiễu chỉ làm lệch nhẹ giá trị gốc khoảng ±0.1 (tránh làm hỏng hình dạng số)
    noise = 0.1 * rng.randn(num_samples, 9)

    # prototypes[y]: với từng đáp án trong y, tự động bốc đúng khuôn mẫu gốc tương ứng ra xếp thành bảng (num_samples, 9)
    # + noise: cộng thêm nhiễu vào từng ô để tạo thành ảnh giả lập bị mờ nhẹ, rồi ép về float32
    X = (prototypes[y] + noise).astype(np.float32)

    # Trả về cặp (bảng đề bài X, tờ đáp án y)
    return X, y

# Step 56 - accuracy
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    # 1. Nếu logits là Tensor thì lấy mảng NumPy (logits.data._np), ngược lại chuyển sang np.asarray(logits)
    arr = logits.data._np if isinstance(logits, Tensor) else np.asarray(logits)

    # 2. Tìm chỉ số lớp có điểm cao nhất trên từng hàng (axis=1)
    preds = np.argmax(arr, axis=1)

    # 3. So sánh preds == labels, lấy trung bình rồi ép kiểu float(...)
    return float(np.mean(preds == np.asarray(labels)))

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    # TODO: build an MLP for X, y and run gradient descent, returning (model, loss_history)
    # 1. Chuyển X thành Tensor không cần đạo hàm bằng tensor_from_data(...)
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    X_t = tensor_from_data(X_arr, requires_grad = False)

    # 2. Tự suy ra số chiều đầu vào (từ X.shape) và số lớp đầu ra (từ max của y + 1)
    in_features = X_arr.shape[1]
    out_features = int(max(y_arr)) + 1

    # 3. Khởi tạo MLP(in_features, hidden, out_features, seed=seed)
    #    và lấy params = model.parameters()
    model = MLP(in_features, hidden, out_features, seed=seed)
    params = model.parameters()

    # 4. Tạo list rỗng để ghi lại loss qua từng epoch
    losses = []

    for _ in range(epochs):
        # 5a. Làm sạch gradient cũ bằng zero_grad(...)
        zero_grad(params)
        # 5b. Chạy forward: tính logits = model(X_t)
        logits = model(X_t)
        # 5c. Tính loss bằng sparse_categorical_cross_entropy(logits, y)
        loss = sparse_categorical_cross_entropy(logits, y_arr)
        # 5d. Ghi lại giá trị scalar loss dạng Python float vào losses
        losses.append(float(loss.lazydata._np.item()))
        # 5e. Lan truyền ngược: loss.backward()
        backward(loss, tensor_from_data(np.ones_like(loss.lazydata._np)))
        # 5f. Cập nhật trọng số: sgd_step(params, learning_rate)
        sgd_step(params, learning_rate)
        

    return model, losses

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

