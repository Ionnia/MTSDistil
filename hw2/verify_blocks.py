"""Побайтовая проверка Q8_0 на нескольких блоках реальных весов каждой части."""
import ctypes as ct
import math
import os
import struct

from quantize import MODELS, QUANTIZER


class GGUFParams(ct.Structure):
    _fields_ = [("no_alloc", ct.c_bool), ("ctx", ct.c_void_p)]


def tensor_offset(path, tensor):
    # Парсер GGUF берём из той же сборки. Через него читается только заголовок:
    # достаточно знать, где начинается нужная матрица в каждом из двух файлов.
    lib = ct.CDLL(str(QUANTIZER.parent / "libggml-base.dylib"))
    for function, signature, result in [
        (lib.gguf_init_from_file, [ct.c_char_p, GGUFParams], ct.c_void_p),
        (lib.gguf_find_tensor, [ct.c_void_p, ct.c_char_p], ct.c_int64),
        (lib.gguf_get_data_offset, [ct.c_void_p], ct.c_size_t),
        (lib.gguf_get_tensor_offset, [ct.c_void_p, ct.c_int64], ct.c_size_t),
        (lib.gguf_free, [ct.c_void_p], None),
    ]:
        function.argtypes, function.restype = signature, result
    ctx = lib.gguf_init_from_file(os.fsencode(path), GGUFParams(True, None))
    if not ctx:
        raise ValueError(path)
    try:
        index = lib.gguf_find_tensor(ctx, tensor.encode())
        if index < 0:
            raise KeyError(tensor)
        return lib.gguf_get_data_offset(ctx) + lib.gguf_get_tensor_offset(ctx, index)
    finally:
        lib.gguf_free(ctx)


def q8_block(weights):
    # Шкалу и её обратную считаем в FP32, как в quantize_row_q8_0_ref.
    scale = ct.c_float(max(map(abs, weights)) / 127).value
    inverse = ct.c_float(1 / scale).value if scale else 0
    codes = []
    for weight in weights:
        value = ct.c_float(weight * inverse).value
        # C roundf на половинах округляет от нуля, в отличие от Python round.
        code = math.floor(abs(value) + 0.5)
        codes.append(-code if value < 0 else code)
    # В файл попадают 2 байта для общей шкалы и по одному байту на каждый вес.
    return struct.pack("<e32b", scale, *codes)


def main():
    for stem, tensor in [("Qwen2-VL-2B-Instruct", "blk.0.attn_q.weight"),
                         ("mmproj-Qwen2-VL-2B-Instruct", "mm.0.weight")]:
        source = MODELS / f"{stem}-f16.gguf"
        target = MODELS / f"{stem}-Q8_0.gguf"
        f16_start, q8_start = tensor_offset(source, tensor), tensor_offset(target, tensor)
        with source.open("rb") as left, target.open("rb") as right:
            for block in [0, 1, 127, 1024]:
                left.seek(f16_start + 64 * block)
                right.seek(q8_start + 34 * block)
                expected = q8_block(struct.unpack("<32e", left.read(64)))
                if expected != right.read(34):
                    raise ValueError(f"Несовпадение {tensor}, блок {block}")
        print(f"{tensor}: 4/4 блока совпали побайтово")


if __name__ == "__main__":
    main()
