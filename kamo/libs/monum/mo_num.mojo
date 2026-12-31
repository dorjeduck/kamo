from std.algorithm import vectorize
from std.math import isnan
from std.math import log as _log_impl, tanh as _tanh_impl
from std.math import sin as _sin_impl, cos as _cos_impl, exp as _exp_impl
from std.memory import unsafe_memcpy
from std.random import rand

from . import MoMatrix, MoVector

comptime PI = 3.141592653589793
comptime eps = 1e-12


def format_float[dtype: DType](f: Scalar[dtype], digits: Int = 2) -> String:
    var v = Float64(f)
    if abs(v) < eps:
        return "0"
    var sign = "-" if v < 0 else ""
    var scale = Float64(10**digits)
    var scaled = Int(abs(v) * scale + 0.5)
    var whole = scaled // Int(scale)
    var frac = scaled % Int(scale)

    var frac_str = String(frac)
    var pad = String("")
    for _ in range(digits - frac_str.byte_length()):
        pad += "0"

    return sign + String(whole) + "." + pad + frac_str


def _sin[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]
    where dtype.is_floating_point():
    return _sin_impl(x)


def _cos[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]
    where dtype.is_floating_point():
    return _cos_impl(x)


def _log[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]
    where dtype.is_floating_point():
    return _log_impl(x)


def _exp[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]
    where dtype.is_floating_point():
    return _exp_impl(x)


def _tanh[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]
    where dtype.is_floating_point():
    return _tanh_impl(x)


def add[
    dtype: DType, width: Int
](x1: SIMD[dtype, width], x2: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return x1 + x2


def sub[
    dtype: DType, width: Int
](x1: SIMD[dtype, width], x2: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return x1 - x2


def mul[
    dtype: DType, width: Int
](x1: SIMD[dtype, width], x2: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return x1 * x2


def div[
    dtype: DType, width: Int
](x1: SIMD[dtype, width], x2: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return x1 / x2


struct MoNum[dtype: DType, simd_width: Int]
    where dtype.is_floating_point():
    @staticmethod
    def split(
        s: String, sep: String, maxsplit: Int = -1
    ) raises -> MoVector[Self.dtype, Self.simd_width]:
        var str_list = s.split(sep, maxsplit)

        var res = MoVector[Self.dtype, Self.simd_width](len(str_list))

        for i in range(len(str_list)):
            res[i] = atof(String(str_list[i])).cast[Self.dtype]()

        return res^

    @staticmethod
    def nantozero(mv: MoVector[Self.dtype, Self.simd_width]):
        for i in range(mv.size):
            if isnan(mv._vec_ptr[unsafe_offset=i]):
                mv._vec_ptr[unsafe_offset=i] = 0

    @staticmethod
    def nantozero(mm: MoMatrix[Self.dtype, Self.simd_width]):
        for i in range(mm.rows * mm.cols):
            if isnan(mm._mat_ptr[unsafe_offset=i]):
                mm._mat_ptr[unsafe_offset=i] = 0

    @staticmethod
    def inplace_copy(
        target: MoVector[Self.dtype, Self.simd_width],
        source: MoVector[Self.dtype, Self.simd_width],
    ):
        unsafe_memcpy(
            dest=target._vec_ptr, src=source._vec_ptr, count=source.size
        )

    @staticmethod
    def inplace_copy(
        target: MoMatrix[Self.dtype, Self.simd_width],
        source: MoMatrix[Self.dtype, Self.simd_width],
    ):
        unsafe_memcpy(
            dest=target._mat_ptr,
            src=source._mat_ptr,
            count=source.cols * source.rows,
        )

    @staticmethod
    def minmax(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> Tuple[Scalar[Self.dtype], Scalar[Self.dtype]]:
        return Self._minmax(mv._vec_ptr, mv.size)

    @staticmethod
    def minmax(
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> Tuple[Scalar[Self.dtype], Scalar[Self.dtype]]:
        return Self._minmax(mm._mat_ptr, mm.rows * mm.cols)

    @staticmethod
    def sum(mv: MoVector[Self.dtype, Self.simd_width]) -> Scalar[Self.dtype]:
        var res: Scalar[Self.dtype] = 0

        def _sum[width: Int](iv: Int) {mut res, imm mv}:
            res += mv._vec_ptr.unsafe_load[width=width](iv).reduce_add()

        vectorize[Self.simd_width](mv.size, _sum)
        return res

    @staticmethod
    def sum(
        mm: MoMatrix[Self.dtype, Self.simd_width], axis: Int
    ) -> MoVector[Self.dtype, Self.simd_width]:
        if axis == 0:
            ##todo optimize
            var res = MoVector[Self.dtype, Self.simd_width](mm.cols)
            for j in range(mm.cols):
                for i in range(mm.rows):
                    res[j] += mm[i, j]
            return res^
        else:
            var res = MoVector[Self.dtype, Self.simd_width](mm.rows)
            for i in range(mm.rows):

                def _sum_row[width: Int](iv: Int) {imm res, imm mm, imm i}:
                    res[i] += mm.load[width](i, iv).reduce_add()

                vectorize[Self.simd_width](mm.cols, _sum_row)
            return res^

    @staticmethod
    def mean(mv: MoVector[Self.dtype, Self.simd_width]) -> Scalar[Self.dtype]:
        return Self.sum(Self.pow(mv) / (Scalar[Self.dtype](mv.size)))

    @staticmethod
    def sin(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_sin](mv)

    @staticmethod
    def cos(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_cos](mv)

    @staticmethod
    def log(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_log](mv)

    @staticmethod
    def sin(
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_sin](mm)

    @staticmethod
    def cos(
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_cos](mm)

    @staticmethod
    def log(
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_log](mm)

    @staticmethod
    def exp(ms: Scalar[Self.dtype]) -> Scalar[Self.dtype]:
        return _exp_impl(ms)

    @staticmethod
    def exp(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_exp](mv)

    @staticmethod
    def exp(
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_exp](mm)

    @staticmethod
    def tanh(ms: Scalar[Self.dtype]) -> Scalar[Self.dtype]:
        return _tanh_impl(ms)

    @staticmethod
    def tanh(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_1[_tanh](mv)

    @staticmethod
    def pow(
        ms: Scalar[Self.dtype], p: Scalar[Self.dtype] = 2
    ) -> Scalar[Self.dtype]:
        return ms**p

    @staticmethod
    def pow(
        mv: MoVector[Self.dtype, Self.simd_width],
        p: Scalar[Self.dtype] = 2,
    ) -> MoVector[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_pow(mv, p)

    @staticmethod
    def pow(
        mm: MoMatrix[Self.dtype, Self.simd_width],
        p: Scalar[Self.dtype] = 2,
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_pow(mm, p)

    @staticmethod
    def linspace(
        start: Scalar[Self.dtype], stop: Scalar[Self.dtype], size: Int
    ) -> MoVector[Self.dtype, Self.simd_width]:
        var res = MoVector[Self.dtype, Self.simd_width](size)
        var step = (stop - start) / Scalar[Self.dtype](size - 1)

        for i in range(size - 1):
            res[i] = start + Scalar[Self.dtype](i) * step
        res[size - 1] = stop

        return res^

    @staticmethod
    def linspace(
        start: Scalar[Self.dtype],
        stop: Scalar[Self.dtype],
        rows: Int,
        cols: Int,
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var res = MoMatrix[Self.dtype, Self.simd_width](rows, cols)

        var size = rows * cols
        var step: Scalar[Self.dtype] = (stop - start) / Scalar[Self.dtype](size - 1)

        for i in range(size - 1):
            res[i] = start + Scalar[Self.dtype](i) * step
        res[size - 1] = stop

        return res^

    @staticmethod
    def linspace2D(
        start: Scalar[Self.dtype],
        stop: Scalar[Self.dtype],
        rows: Int,
        cols: Int,
        axis: Int = 0,
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var res = MoMatrix[Self.dtype, Self.simd_width](rows, cols)

        if axis == 0:
            var step = (stop - start) / Scalar[Self.dtype](cols - 1)

            for i in range(rows):
                for j in range(cols - 1):
                    res[i, j] = start + Scalar[Self.dtype](j) * step
                res[i, cols - 1] = stop

        else:
            var step = (stop - start) / Scalar[Self.dtype](rows - 1)

            for j in range(cols):
                for i in range(rows - 1):
                    res[i, j] = start + Scalar[Self.dtype](i) * step
                res[rows - 1, j] = stop

        return res^

    @staticmethod
    def meshgrid(
        mv1: MoVector[Self.dtype, Self.simd_width],
        mv2: MoVector[Self.dtype, Self.simd_width],
    ) -> Tuple[
        MoMatrix[Self.dtype, Self.simd_width],
        MoMatrix[Self.dtype, Self.simd_width],
    ]:
        var res1 = MoMatrix[Self.dtype, Self.simd_width](mv2.size, mv1.size)
        var res2 = MoMatrix[Self.dtype, Self.simd_width](mv2.size, mv1.size)

        for i in range(mv2.size):
            res1.insert_row(i, mv1)
            res2.insert_row(
                i, MoVector[Self.dtype, Self.simd_width](mv1.size, mv2[i])
            )

        return res1^, res2^

    @staticmethod
    def arange(
        start: Int, stop: Int, step: Int = 1
    ) -> MoVector[Self.dtype, Self.simd_width]:
        var n = (stop - start + step - 1) // step
        var res = MoVector[Self.dtype, Self.simd_width](n)
        for i in range(n):
            res[i] = Scalar[Self.dtype](start + i * step)
        return res^

    @staticmethod
    def diag(
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var res = MoMatrix[Self.dtype, Self.simd_width](mv.size, mv.size)
        for i in range(mv.size):
            res[i, i] = mv[i]
        return res^

    @staticmethod
    def _elemwise_scalar_math[
        func: def[dtype: DType, width: Int] (
            SIMD[dtype, width], SIMD[dtype, width]
        ) thin -> SIMD[dtype, width]
    ](
        mm: MoMatrix[Self.dtype, Self.simd_width], s: Scalar[Self.dtype]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var new_mat = MoMatrix[Self.dtype, Self.simd_width](mm.rows, mm.cols)

        def elemwise_vectorize[width: Int](iv: Int) {imm mm, imm s, imm new_mat}:
            new_mat._mat_ptr.unsafe_store[width=width](
                iv,
                func[Self.dtype, width](
                    mm._mat_ptr.unsafe_load[width=width](iv),
                    SIMD[Self.dtype, width](s),
                ),
            )

        vectorize[Self.simd_width](mm.rows * mm.cols, elemwise_vectorize)

        return new_mat^

    @staticmethod
    @always_inline
    def _elemwise_matrix_matrix[
        func: def[dtype: DType, width: Int] (
            SIMD[dtype, width], SIMD[dtype, width]
        ) thin -> SIMD[dtype, width]
    ](
        mm: MoMatrix[Self.dtype, Self.simd_width],
        mat: MoMatrix[Self.dtype, Self.simd_width],
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var new_mat = MoMatrix[Self.dtype, Self.simd_width](mm.rows, mm.cols)

        def matrix_matrix_vectorize[width: Int](iv: Int) {imm mm, imm mat, imm new_mat}:
            new_mat._mat_ptr.unsafe_store[width=width](
                iv,
                func[Self.dtype, width](
                    mm._mat_ptr.unsafe_load[width=width](iv),
                    mat._mat_ptr.unsafe_load[width=width](iv),
                ),
            )

        vectorize[Self.simd_width](len(mm), matrix_matrix_vectorize)
        return new_mat^

    @staticmethod
    def _elemwise_func_1[
        func: def[dtype: DType, width: Int] (SIMD[dtype, width]) thin -> SIMD[
            dtype, width
        ] where dtype.is_floating_point()
    ](
        mv: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        var new_vec = MoVector[Self.dtype, Self.simd_width](mv.size)

        def _fun[width: Int](iv: Int) {imm mv, imm new_vec}:
            new_vec._vec_ptr.unsafe_store[width=width](
                iv, func[Self.dtype, width](mv._vec_ptr.unsafe_load[width=width](iv))
            )

        vectorize[Self.simd_width](mv.size, _fun)
        return new_vec^

    @staticmethod
    def _elemwise_func_1[
        func: def[dtype: DType, width: Int] (SIMD[dtype, width]) thin -> SIMD[
            dtype, width
        ] where dtype.is_floating_point()
    ](
        mm: MoMatrix[Self.dtype, Self.simd_width]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var new_mat = MoMatrix[Self.dtype, Self.simd_width](mm.rows, mm.cols)

        def _fun[width: Int](iv: Int) {imm mm, imm new_mat}:
            new_mat._mat_ptr.unsafe_store[width=width](
                iv, func[Self.dtype, width](mm._mat_ptr.unsafe_load[width=width](iv))
            )

        vectorize[Self.simd_width](mm.rows * mm.cols, _fun)
        return new_mat^

    @staticmethod
    def _elemwise_func_pow(
        mv: MoVector[Self.dtype, Self.simd_width], p: Scalar[Self.dtype]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        var new_vec = MoVector[Self.dtype, Self.simd_width](mv.size)

        def _fun[width: Int](iv: Int) {imm mv, imm p, imm new_vec}:
            new_vec._vec_ptr.unsafe_store[width=width](
                iv,
                mv._vec_ptr.unsafe_load[width=width](iv)
                ** SIMD[Self.dtype, width](p),
            )

        vectorize[Self.simd_width](len(mv), _fun)
        return new_vec^

    @staticmethod
    def _elemwise_func_pow(
        mm: MoMatrix[Self.dtype, Self.simd_width], p: Scalar[Self.dtype]
    ) -> MoMatrix[Self.dtype, Self.simd_width]:
        var new_mat = MoMatrix[Self.dtype, Self.simd_width](mm.rows, mm.cols)

        def _fun[width: Int](iv: Int) {imm mm, imm p, imm new_mat}:
            new_mat._mat_ptr.unsafe_store[width=width](
                iv,
                mm._mat_ptr.unsafe_load[width=width](iv)
                ** SIMD[Self.dtype, width](p),
            )

        vectorize[Self.simd_width](len(mm), _fun)
        return new_mat^

    @staticmethod
    def _minmax(
        ptr: Pointer[Scalar[Self.dtype], MutUntrackedOrigin], size: Int
    ) -> Tuple[Scalar[Self.dtype], Scalar[Self.dtype]]:
        if size == 0:
            return 0, 0

        var low = ptr[unsafe_offset=0]
        var high = ptr[unsafe_offset=0]

        for i in range(1, size):
            if ptr[unsafe_offset=i] < low:
                low = ptr[unsafe_offset=i]
            if ptr[unsafe_offset=i] > high:
                high = ptr[unsafe_offset=i]
        return low, high
