"""Compile the actual 134 selector and count eligible widths in logged draft rounds."""
import csv
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from maya_draft_trim import DATA, TASKS, totals, require

OUT = DATA / 'maya-xq134.csv'


def selector():
    patch = Path(__file__).with_name('maya-xq134.patch').read_text()
    call = '+        const bool xq_tickets = xq_route134(xq_on, xq_flow, ne, nq, xq_adaptive134());'
    require(patch.count(call) == 2, 'missing IQ or mixed path')
    body = '\n'.join(line[1:] for line in patch.split('@@ -16716')[0].splitlines()
                     if line.startswith('+') and not line.startswith('+++'))
    source = r"""
#include <cstdlib>
#include <cassert>
struct Model {
    static constexpr int kSlots = 128;
    BODY
};
int main(int argc, char **argv) {
    assert(argc == 2);
    const bool adaptive = std::atoi(argv[1]) != 0;
    assert(Model::xq_adaptive134() == adaptive);
    for (int enabled = 0; enabled <= 1; ++enabled)
        for (int flow = 0; flow <= 1; ++flow)
            for (int ne = 0; ne <= Model::kSlots + 1; ++ne)
                for (int nq = 0; nq <= 16; ++nq) {
                    const bool original = enabled && flow && ne <= Model::kSlots;
                    const bool selected = Model::xq_route134(enabled, flow, ne, nq, adaptive);
                    assert(selected == (original && !(adaptive && nq < 4)));
                }
}
""".replace('BODY', body)
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / 'test'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-x', 'c++',
                        '-', '-o', str(exe)], input=source, text=True, check=True)
        for flag in (None, '', '0', '1', '11', '-1'):
            env = os.environ.copy()
            env.pop('DS4_TEST_XQ134', None)
            if flag is not None:
                env['DS4_TEST_XQ134'] = flag
            subprocess.run([str(exe), str(int(flag == '1'))], env=env, check=True)


def extract(root):
    for task in TASKS:
        spans, selected, *_ = totals(task)
        hist = Counter()
        counts = Counter()
        path = root / ('live131-' + task[0] + '-solo') / 'rounds.tsv'
        with path.open() as f:
            for tag, _, _, _, offered, kept, _ in list(csv.reader(f, delimiter='\t'))[1:]:
                if tag == 'r1':
                    continue
                i = int(tag[1:])-2
                require(0 <= i < len(spans) and 0 <= int(kept) <= int(offered) < 16, 'round')
                counts[i,'kept'] += int(kept)
                counts[i,'offered'] += int(offered)
                if int(spans[i]['request']) in selected:
                    hist[int(offered)+1] += 1
        for i, span in enumerate(spans):
            for col in ('kept','offered'):
                require(counts[i,col] == int(span[col]), 'span mismatch')
        for w in range(1,17):
            yield dict(task=task, width=w, rounds=hist[w])


def check(data):
    require(len(data) == 16*len(TASKS), 'geometry')
    for task in TASKS:
        spans, selected, _, _, rows = totals(task)
        group = [r for r in data if r['task'] == task]
        require([int(r['width']) for r in group] == list(range(1,17)), 'widths')
        hist = {int(r['width']):int(r['rounds']) for r in group}
        require(min(hist.values()) >= 0, 'negative count')
        offered = sum(int(s['offered']) for s in spans if int(s['request']) in selected)
        logged = sum(w*n for w,n in hist.items())
        require(logged <= rows and logged-sum(hist.values()) == offered, 'verification totals')
        print(task, 'logged rounds', sum(hist.values()), 'width >=4', sum(hist[w] for w in hist if w>=4),
              'logged rows', logged, 'unassigned rows', rows-logged, file=sys.stderr)


if __name__ == '__main__':
    selector()
    if len(sys.argv) == 2:
        data = list(extract(Path(sys.argv[1])))
    else:
        with OUT.open() as f:
            data = list(csv.DictReader(f))
    check(data)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
