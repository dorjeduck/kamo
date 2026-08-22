from .bar_printer import BarPrinter, BarSettings


def progress_bar(
    total: Int,
    callback: Some[def (Int) -> None],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f(i: Int, mut bs: BarSettings) {imm callback} -> Bool:
        callback(i)
        return True

    progress_bar(total, _f, prefix, postfix, bar_size, bar_fill, bar_empty)


def progress_bar(
    total: Int,
    callback: Some[def (Int) -> Bool],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f(i: Int, mut bs: BarSettings) {imm callback} -> Bool:
        return callback(i)

    progress_bar(total, _f, prefix, postfix, bar_size, bar_fill, bar_empty)


def progress_bar(
    total: Int,
    callback: Some[def (Int, mut BarSettings) -> None],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    def _f(i: Int, mut bs: BarSettings) {imm callback} -> Bool:
        callback(i, bs)
        return True

    progress_bar(total, _f, prefix, postfix, bar_size, bar_fill, bar_empty)


def progress_bar(
    total: Int,
    callback: Some[def (Int, mut BarSettings) -> Bool],
    prefix: String = "",
    postfix: String = "",
    bar_size: Int = 50,
    bar_fill: String = "█",
    bar_empty: String = "░",
):
    """
    A simple progress bar.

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
    for step in range(total):
        if not callback(step, bar_printer.bar_settings):
            bar_printer.print(step)
            break
        bar_printer.print(step + 1)
