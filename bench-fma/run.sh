set -eu
uname -a
clang++ --version
if [[ $(uname) == Linux ]]; then lscpu; else sysctl -n machdep.cpu.brand_string; fi
mkdir -p candidate
python3 - <<'PY'
from pathlib import Path
import re
s=Path("third_party/neon_mathfun.h").read_text()
i=s.index("  y = vmulq_f32(y, x);", s.index("v4sf exp_ps"))
j=s.index("  y = vaddq_f32(y, one);",i)
t=s[i:j].replace("  z = vmulq_f32(x,x);\n","")
t,n=re.subn(r'y = vmulq_f32\(y, (x|z)\);\s*y = vaddq_f32\(y, (c[1-5]|x)\);',r'y = vfmaq_f32(\2, y, \1);',t)
assert n==6
Path('candidate/neon_mathfun.h').write_text(s[:i]+"  z = vmulq_f32(x,x);\n  "+t+s[j:])
PY
for variant in third_party candidate; do
  clang++ -O3 -std=c++17 -pthread -fPIC -shared -fvisibility=hidden -DCT2_ARM64_BUILD -I"$variant" -Ithird_party -Iinclude -Isrc src/cpu/kernels.cc src/cpu/parallel.cc bench-fma/wrap.cc -o "$variant.so"
  clang++ -O3 -S -x c++ -I"$variant" -include neon_mathfun.h /dev/null -o "$variant.s"
  sed -n '/^_*Z6exp_ps.*:/,/^[[:space:]]*ret/p' "$variant.s" | awk '$1 ~ /^(fmla|fadd|fmul)(\.|$)/ {print $1}' | sort | uniq -c
done
python3 bench-fma/test.py
