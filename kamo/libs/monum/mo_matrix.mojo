from std.algorithm import vectorize
from std.memory import Layout, alloc, unsafe_memcpy, unsafe_memset_zero
from std.python import Python, PythonObject
from std.random import rand

from . import MoNum, MoVector

from .mo_num import add, sub, mul, div, format_float


struct MoMatrix[dtype: DType, simd_width: Int](
    Copyable, Movable, Sized, Writable
) where dtype.is_floating_point():
    var _mat_ptr: Pointer[Scalar[Self.dtype], MutUntrackedOrigin]
    var rows: Int
    var cols: Int

    @always_inline
    def __init__(out self, rows: Int, cols: Int):
        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=rows * cols)
        ).unsafe_leak()

        self.rows = rows
        self.cols = cols

        unsafe_memset_zero(self._mat_ptr, self.rows * self.cols)

    def __init__(out self, rows: Int, cols: Int, val: Scalar[Self.dtype]):
        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=rows * cols)
        ).unsafe_leak()

        self.rows = rows
        self.cols = cols

        def _set_val[width: Int](iv: Int) {imm self, imm val}:
            self._mat_ptr.unsafe_store[width=width](iv, val)

        vectorize[Self.simd_width](self.rows * self.cols, _set_val)

    @always_inline
    def __init__(out self, rows: Int, cols: Int, *data: Scalar[Self.dtype]):
        var data_len = len(data)
        self.rows = rows
        self.cols = cols

        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=data_len)
        ).unsafe_leak()

        for i in range(data_len):
            self._mat_ptr[unsafe_offset=i] = data[i]

    @always_inline
    def __init__(
        out self, rows: Int, cols: Int, var list: List[Scalar[Self.dtype]]
    ):
        var list_len = len(list)
        self.rows = rows
        self.cols = cols

        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=list_len)
        ).unsafe_leak()

        for i in range(list_len):
            self._mat_ptr[unsafe_offset=i] = list[i]

    @always_inline
    def __init__(
        out self,
        rows: Int,
        cols: Int,
        mv: MoVector[Self.dtype, Self.simd_width],
    ):
        self.rows = rows
        self.cols = cols
        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.rows * self.cols)
        ).unsafe_leak()

        for i in range(self.rows * self.cols):
            self._mat_ptr[unsafe_offset=i] = mv[i]

    @always_inline
    def __init__(
        out self,
        rows: Int,
        cols: Int,
        var ptr: Pointer[Scalar[Self.dtype], MutUntrackedOrigin],
    ):
        self.rows = rows
        self.cols = cols
        self._mat_ptr = ptr

    def __deinit__(deinit self):
        self._mat_ptr.unsafe_free()

    @always_inline
    def __init__(out self, *, copy: Self):
        self.rows = copy.rows
        self.cols = copy.cols
        self._mat_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.rows * self.cols)
        ).unsafe_leak()
        unsafe_memcpy(
            dest=self._mat_ptr,
            src=copy._mat_ptr,
            count=self.rows * self.cols,
        )

    def __init__(out self, *, deinit move: Self):
        self._mat_ptr = move._mat_ptr
        self.rows = move.rows
        self.cols = move.cols

    def shape(self) -> String:
        return "(" + String(self.rows) + "," + String(self.cols) + ")"

    @always_inline
    def transpose(self) -> MoMatrix[Self.dtype, Self.simd_width]:
        return MoMatrix[Self.dtype, Self.simd_width](
            self.cols, self.rows, self._transpose_order()
        )

    def zero(self):
        unsafe_memset_zero(self._mat_ptr, self.rows * self.cols)

    def __setitem__(self, elem: Int, val: Scalar[Self.dtype]):
        self._mat_ptr.unsafe_store[width=1](elem, val)

    def __setitem__(self, row: Int, col: Int, val: SIMD[Self.dtype, 1]):
        self._mat_ptr.unsafe_store[width=1](row * self.cols + col, val)

    @always_inline
    def __getitem__(self, idx: Int) -> SIMD[Self.dtype, 1]:
        return self._mat_ptr.unsafe_load(idx)

    @always_inline
    def __getitem__(self, x: Int, y: Int) -> SIMD[Self.dtype, 1]:
        return self._mat_ptr.unsafe_load(x * self.cols + y)

    @always_inline
    def __len__(self) -> Int:
        return self.rows * self.cols

    def load[width: Int](self, x: Int, y: Int) -> SIMD[Self.dtype, width]:
        return self._mat_ptr.unsafe_load[width=width](x * self.cols + y)

    def store[width: Int](self, x: Int, y: Int, val: SIMD[Self.dtype, width]):
        self._mat_ptr.unsafe_store[width=width](x * self.cols + y, val)

    def __matmul__(self, mat: Self) -> MoMatrix[Self.dtype, Self.simd_width]:
        var res = MoMatrix[Self.dtype, Self.simd_width](self.rows, mat.cols)
        for m in range(res.rows):
            for k in range(self.cols):

                def dot[
                    width: Int
                ](iv: Int) {imm self, imm mat, imm res, imm m, imm k}:
                    res.store[width](
                        m,
                        iv,
                        res.load[width](m, iv)
                        + self[m, k] * mat.load[width](k, iv),
                    )

                vectorize[Self.simd_width](res.cols, dot)

        return res^

    def __matmul__(
        self, vec: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        if self.cols != vec.size:
            print(
                "trouble __matmul__",
                "vec.size",
                vec.size,
                "self.cols",
                self.cols,
                "self.rows",
                self.rows,
            )

        var res = MoVector[Self.dtype, Self.simd_width](self.rows)
        for m in range(self.rows):

            def dot[width: Int](iv: Int) {imm self, imm vec, imm res, imm m}:
                res.store[width](
                    m,
                    res.load[width](m)
                    + self.load[width](m, iv) * vec.load[width](iv),
                )

            vectorize[Self.simd_width](self.cols, dot)

        return res^

    def __rmatmul__(
        self, vec: MoVector[Self.dtype, Self.simd_width]
    ) -> MoVector[Self.dtype, Self.simd_width]:
        if vec.size != self.rows:
            print("trouble __rmatmul__")
        return self.transpose().__matmul__(vec)

    @always_inline
    def __mul__(self, mat: Self) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_matrix_matrix[mul](
            self, mat
        )

    @always_inline
    def __mul__(self, val: Scalar[Self.dtype]) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_scalar_math[mul](
            self, val
        )

    @always_inline
    def __rmul__(self, val: Scalar[Self.dtype]) -> Self:
        return self.__mul__(val)

    @always_inline
    def __add__(self, mat: Self) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_matrix_matrix[add](
            self, mat
        )

    @always_inline
    def __add__(self, val: Scalar[Self.dtype]) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_scalar_math[add](
            self, val
        )

    @always_inline
    def __sub__(self, mat: Self) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_matrix_matrix[sub](
            self, mat
        )

    @always_inline
    def __sub__(self, val: Scalar[Self.dtype]) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_scalar_math[sub](
            self, val
        )

    @always_inline
    def __iadd__(self, other: Self):
        def matrix_matrix_vectorize[width: Int](iv: Int) {imm self, imm other}:
            self._mat_ptr.unsafe_store[width=width](
                iv,
                self._mat_ptr.unsafe_load[width=width](iv)
                + other._mat_ptr.unsafe_load[width=width](iv),
            )

        vectorize[Self.simd_width](len(self), matrix_matrix_vectorize)

    @always_inline
    def __isub__(self, other: Self):
        self.__iadd__(-other)

    @always_inline
    def __truediv__(self, s: Scalar[Self.dtype]) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_scalar_math[div](
            self, s
        )

    @always_inline
    def __truediv__(self, mat: Self) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_matrix_matrix[div](
            self, mat
        )

    @always_inline
    def __pow__(self, p: Int) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_func_pow(self, p)

    @always_inline
    def __eq__(self, val: Int) -> Self:
        var bool_float_array = Self(self.rows, self.cols)

        def elemwise_vectorize[
            width: Int
        ](iv: Int) {imm self, imm val, imm bool_float_array}:
            var iters = SIMD[Self.dtype, width](0)
            bool_float_array._mat_ptr.unsafe_store[width=width](
                iv,
                self._mat_ptr.unsafe_load[width=width](iv)
                .eq(SIMD[Self.dtype, width](val))
                .select(iters + 1, iters),
            )

        vectorize[Self.simd_width](len(self), elemwise_vectorize)
        return bool_float_array^

    @always_inline
    def __neg__(self) -> Self:
        return MoNum[Self.dtype, Self.simd_width]._elemwise_scalar_math[mul](
            self, -1
        )

    @always_inline
    def __itruediv__(self, s: Scalar[Self.dtype]):
        def elemwise_vectorize[width: Int](iv: Int) {imm self, imm s}:
            self._mat_ptr.unsafe_store[width=width](
                iv,
                div[Self.dtype, width](
                    self._mat_ptr.unsafe_load[width=width](iv),
                    SIMD[Self.dtype, width](s),
                ),
            )

        vectorize[Self.simd_width](len(self), elemwise_vectorize)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("[")

        for i in range(self.rows):
            for j in range(self.cols):
                if j == 0:
                    writer.write("[")
                writer.write(self[i, j])
                if j < self.cols - 1:
                    writer.write(", ")
                elif i < self.rows - 1:
                    writer.write("]\n")
                else:
                    writer.write("]]\n")
        writer.write(
            "MoMatrix: ",
            self.rows,
            "x",
            self.cols,
            " | ",
            "DType:",
            Self.dtype,
            "\n",
        )

    @always_inline
    def formated_str(self, digits: Int = 2) -> String:
        var printStr: String = "["

        for i in range(self.rows):
            for j in range(self.cols):
                if j == 0:
                    printStr += "["
                printStr += format_float(self[i, j], digits)
                if j < self.cols - 1:
                    printStr += ", "
                elif i < self.rows - 1:
                    printStr += "]\n"
                else:
                    printStr += "]]\n"
        printStr += (
            "MoMatrix: "
            + String(self.rows)
            + "x"
            + String(self.cols)
            + " | "
            + "DType:"
            + String(Self.dtype)
            + "\n"
        )
        return printStr

    @always_inline
    def insert(
        self, mv: MoVector[Self.dtype, Self.simd_width], start_pos: Int
    ):
        unsafe_memcpy(
            dest=self._mat_ptr.unsafe_offset(start_pos),
            src=mv._vec_ptr,
            count=len(mv),
        )

    @always_inline
    def insert(
        self, val: Scalar[Self.dtype], start_pos: Int, num: Int, step: Int = 1
    ):
        def _val[
            width: Int
        ](iv: Int) {imm self, imm val, imm start_pos, imm step}:
            self._mat_ptr.unsafe_offset(
                start_pos + iv * step
            ).unsafe_strided_store[width=width](val, step)

        vectorize[Self.simd_width](num, _val)

    @always_inline
    def insert(
        self,
        mv: MoVector[Self.dtype, Self.simd_width],
        start_pos: Int,
        step: Int,
    ):
        def _val[
            width: Int
        ](iv: Int) {imm self, imm mv, imm start_pos, imm step}:
            self._mat_ptr.unsafe_offset(
                start_pos + iv * step
            ).unsafe_strided_store[width=width](mv.load[width](iv), step)

        vectorize[Self.simd_width](mv.size, _val)

    @always_inline
    def insert_row(self, row: Int, val: Scalar[Self.dtype]):
        self.insert(val, row * self.cols, self.cols, 1)

    @always_inline
    def insert_row(self, row: Int, mv: MoVector[Self.dtype, Self.simd_width]):
        unsafe_memcpy(
            dest=self._mat_ptr.unsafe_offset(row * self.cols),
            src=mv._vec_ptr,
            count=len(mv),
        )

    @always_inline
    def insert_col(self, col: Int, val: Scalar[Self.dtype]):
        self.insert(val, col, self.rows, self.cols)

    @always_inline
    def insert_col(self, col: Int, mv: MoVector[Self.dtype, Self.simd_width]):
        self.insert(mv, col, self.cols)

    @always_inline
    def get_row(self, row: Int) -> MoVector[Self.dtype, Self.simd_width]:
        var res = MoVector[Self.dtype, Self.simd_width](self.cols)
        self.get_row(row, res)
        return res^

    @always_inline
    def get_row(self, row: Int, mv: MoVector[Self.dtype, Self.simd_width]):
        unsafe_memcpy(
            dest=mv._vec_ptr,
            src=self._mat_ptr.unsafe_offset(row * self.cols),
            count=len(mv),
        )

    @always_inline
    def get_col(self, col: Int) -> MoVector[Self.dtype, Self.simd_width]:
        var res = MoVector[Self.dtype, Self.simd_width](self.rows)

        def _get_col[width: Int](iv: Int) {imm self, imm col, imm res}:
            res._vec_ptr.unsafe_store[width=width](
                iv,
                self._mat_ptr.unsafe_offset(
                    col + iv * self.cols
                ).unsafe_strided_load[width=width](self.cols),
            )

        vectorize[Self.simd_width](self.rows, _get_col)

        return res^

    @always_inline
    def flatten(self) -> MoVector[Self.dtype, Self.simd_width]:
        var res = MoVector[Self.dtype, Self.simd_width](self.rows * self.cols)

        unsafe_memcpy(
            dest=res._vec_ptr,
            src=self._mat_ptr,
            count=self.rows * self.cols,
        )

        return res^

    @staticmethod
    def rand(
        rows: Int,
        cols: Int,
        low: Scalar[Self.dtype] = 0.0,
        high: Scalar[Self.dtype] = 1.0,
    ) -> Self:
        var res = MoMatrix[Self.dtype, Self.simd_width](rows, cols)
        rand(res._mat_ptr, rows * cols)

        if low != 0 or high != 1:

            def _map[width: Int](iv: Int) {imm res, imm low, imm high}:
                res._mat_ptr.unsafe_store[width=width](
                    iv,
                    (
                        low
                        + res._mat_ptr.unsafe_load[width=width](iv)
                        * (high - low)
                    ),
                )

            vectorize[Self.simd_width](rows * cols, _map)

        return res^

    @staticmethod
    def diag(vec: MoVector[Self.dtype, Self.simd_width]) -> Self:
        var res = Self(vec.size, vec.size)
        for i in range(vec.size):
            res._mat_ptr.unsafe_store[width=1](i * vec.size + i, vec[i])
        return res^

    def to_numpy(self) raises -> PythonObject:
        var np = Python.import_module("numpy")

        var type = np.float32
        if Self.dtype == DType.float64:
            type = np.float64
        elif Self.dtype == DType.float16:
            type = np.float16

        var np_arr = np.zeros([self.rows, self.cols], dtype=type)

        unsafe_memcpy(
            dest=np_arr.__array_interface__["data"][0].unsafe_get_as_pointer[
                Self.dtype
            ](),
            src=self._mat_ptr,
            count=self.rows * self.cols,
        )

        return np_arr^

    def _transpose_order(
        self,
    ) -> Pointer[Scalar[Self.dtype], MutUntrackedOrigin]:
        var new_ptr = alloc(
            Layout[Scalar[Self.dtype]](length=self.rows * self.cols)
        ).unsafe_leak()

        for idx_col in range(self.cols):
            var tmp_ptr = self._mat_ptr.unsafe_offset(idx_col)

            def convert[
                width: Int
            ](iv: Int) {imm self, mut tmp_ptr, imm new_ptr, imm idx_col}:
                new_ptr.unsafe_store[width=width](
                    iv + idx_col * self.rows,
                    tmp_ptr.unsafe_strided_load[width=width](self.cols),
                )
                tmp_ptr = tmp_ptr.unsafe_offset(width * self.cols)

            vectorize[Self.simd_width](self.rows, convert)
        return new_ptr
