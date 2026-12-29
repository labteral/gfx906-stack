"""Inspect the point proposal sampler in linked gfx906 images. Used by maya_linux.py."""
import hashlib
import re
import subprocess as sp
import sys

sys.dont_write_bytecode = True
from maya_cache_replay import require

METRICS = ('group_segment_fixed_size', 'private_segment_fixed_size', 'vgpr_count',
           'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count', 'kernarg_segment_size')


def kernels(tool, co, point):
    """Match actual symbol extents and resource counts even when the new kernel moves code."""
    addr, offset, length = (int(x, 16) for x in re.search(
        r'\] \.text\s+PROGBITS\s+(\w+) (\w+) (\w+)', tool('llvm-readelf', '-WS', co)).groups())
    code = co.read_bytes()[offset:offset+length]
    sizes = {name: (int(loc, 16)-addr, int(size, 16)) for loc, size, name in re.findall(
        r'^(\w+) (\w+) T (\w+)$', tool('llvm-nm', '-S', co), re.M)}
    seen = {}
    for chunk in tool('llvm-readobj', '--notes', co).split('  - .args:')[1:]:
        fields = dict(re.findall(r'^    \.(\w+):\s+(\S+)', chunk, re.M))
        name = fields['name']
        require(name not in seen and fields['wavefront_size'] == '64' and
                fields['max_flat_workgroup_size'] == '1024', 'unexpected sampler shape')
        start, n = sizes[name]
        require(0 <= start < start+n <= length, 'sampler extent')
        if 'point167_kernel' in name:
            args = [(int(off), int(size), kind) for off, size, kind in re.findall(
                r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)', chunk)
                    if not kind.startswith('hidden_')]
            require(point and fields['uses_dynamic_stack'] == 'false' and args == [
                (0, 8, 'global_buffer'), (8, 4, 'by_value'), (16, 80, 'by_value'),
                (96, 20, 'by_value'), (120, 8, 'global_buffer')], 'unexpected point sampler ABI')
        seen[name] = dict(code_bytes=n, **{k: int(fields[k]) for k in METRICS},
                          sha256=hashlib.sha256(code[start:start+n]).hexdigest())
    require(len(seen) == 4 + point and set(seen) == set(sizes), 'sampler kernel coverage')
    return seen


def host(tool, obj, name):
    """Require the kernel handle in both HIP registration and the host wrapper."""
    symbols = tool('llvm-nm', '-S', obj)
    slot, = re.findall(r'^(\w+) 0*8 d ' + re.escape(name) + '$', symbols, re.M)
    refs = tool('llvm-objdump', '-r', obj).split('RELOCATION RECORDS FOR [.text]:\n')[1].split('\n\n')[0]
    lines = refs.splitlines()
    for symbol, distance, call in (('__hip_module_ctor', 2, '__hipRegisterFunction'),
                                   (r'\w+15sample_point167\w+', 1, 'hipLaunchKernel')):
        entry, = re.findall(r'^(\w+) (\w+) [tT] ' + symbol + '$', symbols, re.M)
        start, size = (int(x, 16) for x in entry)
        addresses = []
        for i, line in enumerate(lines):
            m = re.fullmatch(r'([a-f0-9]+)\s+R_X86_64_PC32\s+\.data\.rel\.ro\+0x(\w+)', line)
            if m and int(m[2], 16)+4 == int(slot, 16) and start <= int(m[1], 16) < start + size:
                require(call in lines[i+distance], 'unexpected point handle reference')
                addresses.append(m[1])
        require(len(addresses) == 1, 'missing point call to ' + call)


def verify_images(root, cc, env, original, candidate, left, right, obj):
    def tool(name, *args):
        return sp.check_output([cc.with_name(name), *args], env=env, text=True, cwd=root)
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
    paths = [root / (p.name + '.sampler.co') for p in (original, candidate)]
    require(pairs == [tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)],
            'changed a device image outside the sampler')
    old, new = (kernels(tool, p, i == 1) for i, p in enumerate(paths))
    name, = set(new) - set(old)
    require('point167_kernel' in name and all(new[k] == r for k, r in old.items()),
            'modified an existing sampler body or its resource counts')
    host(tool, obj, name)
    r = new[name]
    require(r['private_segment_fixed_size'] == r['vgpr_spill_count'] == r['sgpr_spill_count'] == 0 and
            r['group_segment_fixed_size'] == 13848, 'unexpected sampler workspace')
    print('PASS  32 unchanged images, four exact sampler bodies, point launch and registration', file=sys.stderr)
    print('PASS  point167', r, file=sys.stderr)
