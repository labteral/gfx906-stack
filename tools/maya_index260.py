"""Add an independent IQ1_S index switch to the temporary linked CPU benchmark."""
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_cpu_offline import require, slice_code
from maya_iq1_single import add_planes
from maya_share253 import modified

DIRECT = {'index259':'stage251', 'shared259':'share253'}
FLAG = 'MAYA_BENCH_INDEX259'


def reader(src, direct):
    """Reuse the precise index helper and call site from the stand-alone overlay."""
    helper = slice_code(direct, '// Each word carries four 3-bit high fields', 'inline constexpr int max_blocks')
    first = '        alignas(32) uint16_t ix[32*max_blocks];\n'
    end = '        for (int i=0; i<nb; ++i) {\n            const __m128i qh='
    # Both original loops start with the same load. Stop at the second.
    prefix = slice_code(src,first,'            const __m128i ls16 =')
    require(prefix.count(end)==2,'unexpected high-word loads')
    old = prefix[:prefix.rindex(end)]
    new = slice_code(direct,first,end)
    require(new.count('indices259(x[i],ix+32*i)')==1 and src.count(old+end)==1,'unexpected index passes')
    src = modified(src,'template<bool Fa>\nIQ_F16C void rows',
                   helper+'template<bool Fa, bool Direct>\nIQ_F16C void rows')
    src = modified(src,old,first+'        if constexpr (Direct) {\n'+new[len(first):]+
                   '        } else {\n'+old[len(first):]+'        }\n')
    # One dispatch per row range. Announce only a successfully selected reader.
    # Initialization is thread safe and happens before the first timed call.
    dispatch = '''
    static const auto fn=[] {
        const bool direct=enabled(std::getenv("MAYA_BENCH_INDEX259"));
        std::fprintf(stderr,"index260 direct=%d\\n",int(direct));
        return direct ? rows<true,true> : rows<true,false>;
    }();
    fn('''
    return modified(src,'    rows<true>(',dispatch.lstrip('\n'))


def build(root,env,compile_bench):
    """Keep both readers in one executable. Restore both inputs even if compilation fails."""
    source = root/'index260'
    (source/'src/ds4').mkdir(parents=True)
    patch_env = dict(env,GIT_CEILING_DIRECTORIES=str(root.resolve()))
    def run(cmd):
        return sp.run(cmd,cwd=source,env=patch_env,stdout=sp.PIPE,check=True,timeout=60)
    add_planes(source,'index259',run)
    name = 'maya_pair248.hpp'
    direct = (source/name).read_text()
    headers = [root/name,root/'maya/src/ds4'/name]
    saved = {path:path.read_bytes() for path in headers}
    try:
        for path in headers:
            path.write_text(reader(saved[path].decode(),direct))
        return compile_bench()
    finally:
        for path,data in saved.items():
            path.write_bytes(data)


def verify(lines,arm):
    require(arm in ('stock',*DIRECT.values(),*DIRECT),'unknown IQ1_S path')
    actual = [line for line in lines if line.startswith('index260')]
    want = [] if arm=='stock' else [f'index260 direct={int(arm in DIRECT)}']
    require(actual==want,'missing or unexpected CPU index selection')
    return DIRECT.get(arm,arm)
