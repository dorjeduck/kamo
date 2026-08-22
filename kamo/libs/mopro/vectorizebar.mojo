from .bar_printer import BarPrinter, BarSettings


def vectorize_bar[
    nelts: Int
](
    total: Int,
    callback: Some[def[width: Int] (Int) -> None],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f[width: Int](iv: Int, mut bs: BarSettings) {imm callback} -> Bool:
        callback[width](iv)
        return True

    vectorize_bar[nelts](
        total, _f, prefix, postfix, bar_size, bar_fill, bar_empty
    )


def vectorize_bar[
    nelts: Int
](
    total: Int,
    callback: Some[def[width: Int] (Int) -> Bool],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f[width: Int](iv: Int, mut bs: BarSettings) {imm callback} -> Bool:
        return callback[width](iv)

    vectorize_bar[nelts](
        total, _f, prefix, postfix, bar_size, bar_fill, bar_empty
    )


def vectorize_bar[
    nelts: Int
](
    total: Int,
    callback: Some[def[width: Int] (Int, mut BarSettings) -> None],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f[width: Int](iv: Int, mut bs: BarSettings) {imm callback} -> Bool:
        callback[width](iv, bs)
        return True

    vectorize_bar[nelts](
        total, _f, prefix, postfix, bar_size, bar_fill, bar_empty
    )


def vectorize_bar[
    nelts: Int
](
    total: Int,
    callback: Some[def[width: Int] (Int, mut BarSettings) -> Bool],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    """
    A simple progress bar for vectorized loops.

    Parameters:
        nelts: Number of elements for the vectorized operations.

    Args:
        total: The number of iterations.
        callback: Function to call in each iteration.
        prefix: Prefix string to display before the progress bar. (default: '')
        postfix: Postfix string to display after the progress bar. (default: '')
        bar_size: The size of the progress bar. (default: 50)
        bar_fill: Bar fill character.  (default: "█")
        bar_empty: Bar empty character. (default: "░")
    """

    var bar_printer = BarPrinter(
        total, BarSettings(prefix, postfix, bar_size, bar_fill, bar_empty)
    )

    bar_printer.print(0)

    for step in range(total // nelts):
        if not callback[nelts](step * nelts, bar_printer.bar_settings):
            break
        bar_printer.print(step * nelts + 1)

    for i in range(total % nelts):
        var step = (total // nelts) * nelts + i
        if not callback[1](step, bar_printer.bar_settings):
            bar_printer.print(step)
            break
        bar_printer.print(step + 1)
