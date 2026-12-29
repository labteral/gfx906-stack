"""Private in-memory benchmark for maya_context198.py --timing."""
from collections import Counter
from pathlib import Path
import sys

from maya_context198 import FOLDS, HISTORY, LAYERS, STRIDE, choices, mask, require, write


def benchmark(windows):
    """Time the two native scorers on precomputed masks, never the replay planner."""
    import ctypes
    import os
    from statistics import median
    import subprocess
    import tempfile
    from time import perf_counter_ns

    import numpy as np
    from maya_policy import signals
    from maya_policy_cpu_test import compare
    tools = Path(__file__).parent
    original = (tools/'maya_policy_cpu.hpp').read_text()
    driver = (tools/'maya_policy_cpu.cpp').read_text()
    # Make a separate copy of the packed scorer in the temporary build only.
    def replace(src,old,new):
        require(src.count(old)==1, 'scorer source drift')
        return src.replace(old,new)

    trial = replace(original,'    Bits anchors[','    Bits tails[layers / stride][history]{}, final{};\n    Bits anchors[')
    trial = replace(trial,'const int dice =','const int full =')
    trial = replace(trial,'            const int score =',"""            for (size_t w = 0; w < common.size(); ++w)
                common[w] = final[w] & tails[layer / stride][index][w];
            const int dice = (3 * full + 1024 * count(common) / 6) / 4;
            const int score =""")
    trial = replace(trial,'        anchors[layer / stride][cursor] = query;',
                    '        tails[layer / stride][cursor] = final;\n        anchors[layer / stride][cursor] = query;')
    last = replace(driver,'state->visit(layer, query, output);',"""if (layer % stride == 0) {
                std::memcpy(state->final.data(), input + query.size(), sizeof(query));
                input += query.size();
            }
            state->visit(layer, query, output);""")

    _,start,stop = FOLDS[-1]
    ordered = [w[start:stop] for w in windows]
    groups = [[(n,Counter(ids),m) for n,ids,m in group] for group in ordered]
    n = stop-start
    funcs,inputs,times = {},{},[[],[]]
    result = np.empty((n,LAYERS,384),dtype='int64')
    with tempfile.TemporaryDirectory() as tmp:
        for i,(header,cpp) in enumerate(((original,driver),(trial,last))):
            folder = Path(tmp)/str(i)
            folder.mkdir()
            (folder/'maya_policy_cpu.hpp').write_text(header)
            (folder/'run.cpp').write_text(cpp)
            lib = folder/'native.so'
            option = '-dynamiclib' if sys.platform=='darwin' else '-shared'
            subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC',option,
                            folder/'run.cpp','-o',lib],check=True)
            fn = ctypes.CDLL(str(lib)).maya_policy_scores
            fn.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
            fn.restype = ctypes.c_size_t
            funcs[i] = fn
            words = bytearray()
            for visit in zip(*ordered,strict=True):
                for layer,(_,ids,_) in enumerate(visit):
                    words.extend(mask(set(ids)).to_bytes(48,'little'))
                    if i and layer%STRIDE == 0:
                        words.extend(mask(ids[-6:]).to_bytes(48,'little'))
            inputs[i] = np.frombuffer(words,dtype='<u8').astype('uint64',copy=False)
            require(inputs[i].size == n*(LAYERS+i*LAYERS//STRIDE)*6,'mask shape')
            memory = fn(inputs[i].ctypes.data,result.ctypes.data,n)
            require(memory == 2563608+i*(LAYERS//STRIDE*HISTORY+1)*48,'scorer size')
            if i == 0:
                compare(groups,result)
            else:
                lists = list(choices(ordered,'last'))
                for layer,group in enumerate(groups):
                    freq = np.zeros(384,dtype='int64')
                    best = (row[layer//STRIDE] for row in lists)
                    for t,(scores,unit) in enumerate(signals(group,best)):
                        expected = np.asarray(scores,dtype='int64')+unit*freq
                        require(np.array_equal(result[t,layer],expected),'last-row score mismatch')
                        freq[list(group[t][1])] += 1
                        if t >= 32:
                            freq[list(group[t-32][1])] -= 1
            print(('votes','last')[i],result.size,'scores checked,',memory,'bytes',file=sys.stderr)
        samples = []
        for pair in range(13):
            for i in ((0,1) if pair%2==0 else (1,0)):
                before = perf_counter_ns()
                used = funcs[i](inputs[i].ctypes.data,result.ctypes.data,n)
                elapsed = perf_counter_ns()-before
                require(used > 0,'timed scorer failed')
                if pair:
                    times[i].append(elapsed)
                    samples.append(dict(pair=pair,policy=('votes','last')[i],windows=n,wall_ns=elapsed))
        delta = [(b-a)/1000/n for a,b in zip(*times,strict=True)]
        print('Median paired change %.2f us/window, %d/12 slower'%(median(delta),sum(x>0 for x in delta)),file=sys.stderr)
        write(samples)
