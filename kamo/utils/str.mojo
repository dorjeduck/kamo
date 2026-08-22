from kamo import dtype

comptime SD = Scalar[dtype]


def int_to_padded_string(n: Int, width: Int, pad_str: String = " ") -> String:
    var res: String = ""
    for _ in range(width - String(n).byte_length()):
        res += pad_str
    return res + String(n)


def str_maxlen(s: String, mlen: Int) -> String:
    var res = String("")
    var count = 0
    for cp in s.codepoint_slices():
        if count >= mlen:
            break
        res += String(cp)
        count += 1
    return res
