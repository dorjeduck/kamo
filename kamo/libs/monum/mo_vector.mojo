from std.algorithm import vectorize
from std.math import exp as _exp
from std.memory import Layout, alloc, unsafe_memcpy, unsafe_memset_zero
from std.python import Python, PythonObject
from std.random import rand

from . import MoNum

from .mo_num import add, sub, mul, div, format_float


struct MoVector[dtype: DType, simd_width: Int](
    Copyable, Movable, Sized, Writable
) where dtype.is_floating_point():
    var _vec_ptr: Pointer[Scalar[Self.dtype], MutUntrackedOrigin]
    var size: Int

    def __init__(out self, size: Int):
        self.size = size
        self._vec_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=size)
        ).unsafe_leak()
        unsafe_memset_zero(self._vec_ptr, self.size)

    def __init__(out self, size: Int, val: Scalar[Self.dtype]):
        self.size = size
        self._vec_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=size)
        ).unsafe_leak()

        def _set_val[width: Int](iv: Int) {imm self, imm val}:
            self._vec_ptr.unsafe_store[width=width](iv, val)

        vectorize[Self.simd_width](self.size, _set_val)

    def __init__(out self, size: Int, *data: Scalar[Self.dtype]):
        self.size = size
        self._vec_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.size)
        ).unsafe_leak()
        for i in range(self.size):
            self._vec_ptr[unsafe_offset=i] = data[i]

    def __init__(
        out self,
        size: Int,
        ptr: Pointer[Scalar[Self.dtype], MutUntrackedOrigin],
    ):
        self.size = size
        self._vec_ptr = ptr

    def __init__(out self, list: List[Scalar[Self.dtype]]):
        self.size = len(list)
        self._vec_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.size)
        ).unsafe_leak()
        for i in range(self.size):
            self._vec_ptr[unsafe_offset=i] = list[i]

    def __init__(out self, *, copy: Self):
        self.size = copy.size
        self._vec_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.size)
        ).unsafe_leak()
        unsafe_memcpy(dest=self._vec_ptr, src=copy._vec_ptr, count=self.size)

    def __init__(out self, *, deinit move: Self):
        self._vec_ptr = move._vec_ptr
        self.size = move.size

    def __deinit__(deinit self):
        self._vec_ptr.unsafe_free()

    @always_inline
    def __setitem__(self, idx: Int, val: Scalar[Self.dtype]):
        self._vec_ptr.unsafe_store[width=1](idx, val)

    @always_inline
    def __getitem__(self, idx: Int) -> SIMD[Self.dtype, 1]:
        return self._vec_ptr.unsafe_load(idx)

    @always_inline
    def __mul__(self, val: Scalar[Self.dtype]) -> Self:
        return self._elemwise_scalar_math[mul](val)

    @always_inline
    def __mul__(self, vec: Self) -> Self:
        return self._elemwise_vec_vec[mul](vec)

    @always_inline
    def __add__(self, vec: Self) -> Self:
        return self._elemwise_vec_vec[add](vec)

    @always_inline
    def __add__(self, val: Scalar[Self.dtype]) -> Self:
        return self._elemwise_scalar_math[add](val)

    @always_inline
    def __sub__(self, vec: Self) -> Self:
        return self._elemwise_vec_vec[sub](vec)

    @always_inline
    def __sub__(self, val: Scalar[Self.dtype]) -> Self:
        return self._elemwise_scalar_math[sub](val)

    @always_inline
    def __iadd__(self, other: Self):
        def tensor_tensor_vectorize[
            width: Int
        ](idx: Int) {imm self, imm other}:
            self._vec_ptr.unsafe_store[width=width](
                idx,
                self._vec_ptr.unsafe_load[width=width](idx)
                + other._vec_ptr.unsafe_load[width=width](idx),
            )

        vectorize[Self.simd_width](len(self), tensor_tensor_vectorize)

    @always_inline
    def __isub__(self, other: Self):
        self.__iadd__(-other)

    def __radd__(self, val: Scalar[Self.dtype]) -> Self:
        return self.__add__(val)

    def __rsub__(self, val: Scalar[Self.dtype]) -> Self:
        return (-self).__add__(val)

    def __rmul__(self, val: Scalar[Self.dtype]) -> Self:
        return self.__mul__(val)

    def __matmul__(self, vec: Self) -> Scalar[Self.dtype]:
        return MoNum[Self.dtype, Self.simd_width].sum(self * vec)

    @always_inline
    def __truediv__(self, s: Scalar[Self.dtype]) -> Self:
        return self._elemwise_scalar_math[div](s)

    @always_inline
    def __truediv__(self, vec: Self) -> Self:
        return self._elemwise_vec_vec[div](vec)

    @always_inline
    def __itruediv__(self, s: Scalar[Self.dtype]):
        def elemwise_vectorize[width: Int](idx: Int) {imm self, imm s}:
            self._vec_ptr.unsafe_store[width=width](
                idx,
                div(
                    self._vec_ptr.unsafe_load[width=width](idx),
                    SIMD[Self.dtype, width](s),
                ),
            )

        vectorize[Self.simd_width](len(self), elemwise_vectorize)

    @always_inline
    def __neg__(self) -> Self:
        return self._elemwise_scalar_math[mul](-1)

    @always_inline
    def __pow__(self, p: Int) -> Self:
        return self._elemwise_pow(p)

    @always_inline
    def __eq__(self, val: Int) -> Self:
        var bool_float_array = Self(len(self))

        def elemwise_vectorize[
            width: Int
        ](idx: Int) {imm self, imm val, imm bool_float_array}:
            var iters = SIMD[Self.dtype, width](0)
            bool_float_array._vec_ptr.unsafe_store[width=width](
                idx,
                self._vec_ptr.unsafe_load[width=width](idx)
                .eq(SIMD[Self.dtype, width](val))
                .select(iters + 1, iters),
            )

        vectorize[Self.simd_width](len(self), elemwise_vectorize)
        return bool_float_array^

    @always_inline
    def exp(self) -> Self:
        return self._elemwise_exp()

    @always_inline
    def __len__(self) -> Int:
        return self.size

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")
        for i in range(self.size):
            if i > 0:
                writer.write(", ")
            writer.write(self._vec_ptr[unsafe_offset=i])
        writer.write("]")

    @always_inline
    def formated_str(self, digits: Int = 2) -> String:
        var printStr: String = "["
        for i in range(self.size):
            if i > 0:
                printStr += ", "
            printStr += format_float(self._vec_ptr[unsafe_offset=i], digits)
        printStr += "]"
        return printStr

    @staticmethod
    def rand(size: Int) -> MoVector[Self.dtype, Self.simd_width]:
        var res = MoVector[Self.dtype, Self.simd_width](size)
        rand(res._vec_ptr, size)
        return res^

    def to_numpy(self) raises -> PythonObject:
        var np = Python.import_module("numpy")

        var type = np.float32
        if Self.dtype == DType.float64:
            type = np.float64
        elif Self.dtype == DType.float16:
            type = np.float16

        var np_vec = np.zeros(self.size, dtype=type)

        unsafe_memcpy(
            dest=np_vec.__array_interface__["data"][0].unsafe_get_as_pointer[
                Self.dtype
            ](),
            src=self._vec_ptr,
            count=len(self),
        )

        return np_vec^

    @always_inline
    def zero(self):
        unsafe_memset_zero(self._vec_ptr, self.size)

    @always_inline
    def load[width: Int](self, idx: Int) -> SIMD[Self.dtype, width]:
        return self._vec_ptr.unsafe_load[width=width](idx)

    @always_inline
    def store[width: Int](self, idx: Int, val: SIMD[Self.dtype, width]):
        self._vec_ptr.unsafe_store[width=width](idx, val)

    @always_inline
    def _elemwise_scalar_math[
        func: def[dtype: DType, width: Int](
            SIMD[dtype, width], SIMD[dtype, width]
        ) thin -> SIMD[dtype, width]
    ](self, s: Scalar[Self.dtype]) -> Self:
        var new_vect = Self(self.size)

        def elemwise_vectorize[
            width: Int
        ](idx: Int) {imm self, imm s, imm new_vect}:
            new_vect._vec_ptr.unsafe_store[width=width](
                idx,
                func[Self.dtype, width](
                    self._vec_ptr.unsafe_load[width=width](idx),
                    SIMD[Self.dtype, width](s),
                ),
            )

        vectorize[Self.simd_width](self.size, elemwise_vectorize)
        return new_vect^

    @always_inline
    def _elemwise_vec_vec[
        func: def[dtype: DType, width: Int](
            SIMD[dtype, width], SIMD[dtype, width]
        ) thin -> SIMD[dtype, width]
    ](self, vec: Self) -> Self:
        var new_vect = Self(self.size)

        def tensor_tensor_vectorize[
            width: Int
        ](idx: Int) {imm self, imm vec, imm new_vect}:
            new_vect._vec_ptr.unsafe_store[width=width](
                idx,
                func[Self.dtype, width](
                    self._vec_ptr.unsafe_load[width=width](idx),
                    vec._vec_ptr.unsafe_load[width=width](idx),
                ),
            )

        vectorize[Self.simd_width](self.size, tensor_tensor_vectorize)
        return new_vect^

    @always_inline
    def _elemwise_pow(self, p: Int) -> Self:
        var new_vect = Self(self.size)

        def pow_vectorize[
            width: Int
        ](idx: Int) {imm self, imm p, imm new_vect}:
            new_vect._vec_ptr.unsafe_store[width=width](
                idx, self._vec_ptr.unsafe_load[width=width](idx) ** p
            )

        vectorize[Self.simd_width](self.size, pow_vectorize)
        return new_vect^

    @always_inline
    def _elemwise_exp(self) -> Self:
        var new_vect = Self(self.size)

        def exp_vectorize[width: Int](idx: Int) {imm self, imm new_vect}:
            new_vect._vec_ptr.unsafe_store[width=width](
                idx, _exp(self._vec_ptr.unsafe_load[width=width](idx))
            )

        vectorize[Self.simd_width](self.size, exp_vectorize)
        return new_vect^
