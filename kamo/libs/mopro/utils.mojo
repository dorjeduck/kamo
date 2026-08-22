def format_float(f: Float32, digits: Int = 2) -> String:
    if f == 0:
        return "0"
    var sign = "-" if f < 0 else ""
    var scale = 10**digits
    var scaled = Int(abs(Float64(f)) * Float64(scale) + 0.5)
    var whole = scaled // scale
    var frac = scaled % scale

    var frac_str = String(frac)
    var pad = String("")
    for _ in range(digits - frac_str.byte_length()):
        pad += "0"

    return sign + String(whole) + "." + pad + frac_str


def mult_string(s: String, mul: Int) -> String:
    var res: String = s
    for _ in range(mul - 1):
        res += s
    return res


def int_to_padded_string(n: Int, width: Int, pad_str: String = " ") -> String:
    var res: String = ""
    for _ in range(width - String(n).byte_length()):
        res += pad_str
    return res + String(n)


def format_seconds(seconds: Int) -> String:
    var hours = seconds // 3600
    var minutes = (seconds % 3600) // 60
    var secs = seconds % 60

    var minutes_str = int_to_padded_string(minutes, 2, "0")
    var seconds_str = int_to_padded_string(secs, 2, "0")

    if hours > 0:
        return String(hours) + ":" + minutes_str + ":" + seconds_str

    return minutes_str + ":" + seconds_str
