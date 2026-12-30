"""Limit only Maya's IQ selector in disposable parity checks on wider x86 hosts."""
import re
from maya_cpu_offline import require
from maya_share253 import modified

KEY = 'GFX906_TEST_CAP268'
HOOK = '    static const IqCpuIsa c = iq_isa();'
CONTROL = r'''    static const IqCpuIsa c = [] {
        IqCpuIsa cap = iq_isa();
        const char* test = std::getenv("GFX906_TEST_CAP268");
        if (test && !std::strcmp(test, "1")) {
            cap.w512 = cap.x512 = cap.pop512 = cap.z512 = false;
            cap.vnni256 = cap.vnni512 = false;
            std::fprintf(stderr, "cap268 avx2=%d f16c=%d bmi2=%d wide=%d\n",
                         int(cap.avx2), int(cap.f16c), int(cap.bmi2),
                         int(cap.w512 || cap.x512 || cap.pop512 || cap.z512 || cap.vnni256 || cap.vnni512));
        }
        return cap;
    }();'''


def instrument(root):
    # Both files are comparison fixtures. The timed benchmark, the original
    # engine and all sources under the pinned Maya tree stay untouched.
    for name in ('iq_down264.inc','iq_choice_instrumented.cpp'):
        f = root/name
        f.write_text(modified(f.read_text(),HOOK,CONTROL))


def audit(lines,capped):
    tags = [s for s in lines if s.startswith('cap268')]
    require(not tags if not capped else
            len(tags)==1 and re.fullmatch(r'cap268 avx2=1 f16c=1 bmi2=[01] wide=0',tags[0]),
            'unexpected or missing AVX2 selector limit')
    return [s for s in lines if not s.startswith('cap268')]


def readers(gate,*down):
    require(0<=gate<=4 and len(set(down))==1 and 0<=down[0]<=3,
            'unexpected IQ reader with AVX-512 and VNNI disabled')
