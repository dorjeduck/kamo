from std.time import perf_counter

from .utils import (
    format_seconds,
    int_to_padded_string,
    mult_string,
)


@fieldwise_init
struct BarSettings(Copyable, Movable):
    var prefix: String
    var postfix: String
    var bar_size: Int
    var bar_fill: String
    var bar_empty: String


struct BarPrinter(Writable):
    var total: Int
    var bar_settings: BarSettings

    var total_size: Int
    var start: Float64

    def __init__(out self, total: Int, var bar_settings: BarSettings):
        self.total = total
        self.bar_settings = bar_settings^

        self.total_size = String(total).byte_length()
        self.start = 0

    def print(mut self, step: Int):
        if step == 0:
            self.start = perf_counter()
        var bar: String = "|"
        for j in range(self.bar_settings.bar_size):
            if j < (step * self.bar_settings.bar_size) // self.total:
                bar += self.bar_settings.bar_fill
            else:
                bar += self.bar_settings.bar_empty

        var prefix_space = (
            " " if self.bar_settings.prefix.byte_length() > 0 else ""
        )

        bar += "|"
        var percent_str = (
            int_to_padded_string(100 * step // self.total, 3) + "%"
        )
        var step_str = int_to_padded_string(step, self.total_size)

        var elapsed_time = perf_counter() - self.start
        var elapsed_str = format_seconds(Int(elapsed_time))

        var rate = (
            Float64(step + 1) / elapsed_time if elapsed_time > 0 and step > 0 else 0.0
        )
        var rate_str = String(Int(rate)) + " it/s"

        var remaining_time = (
            Float64(self.total - step) / rate if rate > 0 else 0.0
        )
        var remaining_str = format_seconds(Int(remaining_time))

        var postfix_str = (
            "" if self.bar_settings.postfix.byte_length()
            == 0 else ", " + self.bar_settings.postfix
        )

        var info_str = (
            "["
            + elapsed_str
            + "<"
            + remaining_str
            + ", "
            + rate_str
            + postfix_str
            + "]"
        )

        print(
            "\r"
            + self.bar_settings.prefix
            + prefix_space
            + percent_str
            + " "
            + bar
            + " "
            + step_str
            + "/"
            + String(self.total)
            + " "
            + info_str,
            end="   ",
            flush=True,
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write("prefix: ", self.bar_settings.prefix, "\n")
        writer.write("postfix: ", self.bar_settings.postfix, "\n")
        writer.write("bar_size: ", self.bar_settings.bar_size, "\n")
        writer.write("bar_fill: ", self.bar_settings.bar_fill, "\n")
        writer.write("bar_empty: ", self.bar_settings.bar_empty)
