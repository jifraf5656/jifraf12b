# Q3_H128/Q8_H128 çekirdek kodunu llama.cpp kaynaklarından olduğu gibi kopyalar (NEON öykünme testleri için).
# Kullanım: python neon_kod_cikar.py LLAMA_DIZINI CIKIS_DIZINI
import sys, pathlib
src = pathlib.Path(sys.argv[1]) / 'ggml' / 'src' / 'ggml-cpu'
out = pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
q = (src / 'quants.c').read_text()
a = q.index('// Bit-identical to quantize_row_q8_h128_ref')
b = q.index('\n}\n', q.index('void quantize_row_q8_h128(')) + 3
c = q.index('// Q3_H128 x Q8_H128: sum over blocks')
d = q.index('\n}\n', q.index('void ggml_vec_dot_q3_h128_q8_h128(')) + 3
(out / 'quants_q3h.inc').write_text(q[a:b] + '\n' + q[c:d])
r = (src / 'repack.cpp').read_text()
a = r.index('// ====================== Q3_H128')
b = r.index('namespace ggml::cpu::repack {', a)
(out / 'repack_q3h.inc').write_text(r[a:b])
print('quants_q3h.inc', (out / 'quants_q3h.inc').stat().st_size, 'repack_q3h.inc', (out / 'repack_q3h.inc').stat().st_size)
