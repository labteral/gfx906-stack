#!/usr/bin/env python3
"""Check XS startup and dispatch markers without printing paths or log content."""
import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import sys

FORMATS = ("IQ1_S/IQ1_S/IQ1_S 6912000 B", "IQ1_S/IQ1_S/IQ2_XXS 7649280 B")
PIN = "ds4: PCIe lane: pin by need: "
PINNED = re.compile(re.escape(PIN) + r"(\d{1,5}\.\d) of the copies' (\d{1,5}\.\d) GB pinned, "
                    r"the most-used layers first \(\d+\.\d s\): those pulled in place, the rest through the staging")
STREAM = re.compile(r"ds4: PCIe lane: 40 layers on 1 GPU\(s\) stream some of a token's CPU-lane experts "
                    r"\(1 reading threads; timed, \d+ ms\)")
NUMBER = r"([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)"
CHECK = re.compile(r"ds4: lane check: (.+?): an expert on the CPU lane vs streamed to CUDA0: "
                   r"(\d{1,5}) of 20480 outputs bit-identical, max \|diff\| " + NUMBER +
                   r" \(" + NUMBER + r" of the largest output\)")
TIMEOUT = ("ds4: PCIe lane: the device's pull of streamed experts not seen by the host - "
           "decode times the CPU lane alone")
VOTE = re.compile(r"ds4: vote138 windows=(\d{1,15}) resets=0 skipped=0")
GATE = re.compile(r"maya ds4 ne143 selected projection=gate_up type=19 capacity=([23])")
GROUPS = re.compile(r"maya ds4 groups153 selected capacity=([4568]) blocks=(\d{1,4}) full=(\d{1,4})")
PLANES = {'planes233-1gb': (78, 38), 'planes233-4gb': (308, 158),
          'tile238-1gb': (78, 38), 'tile238-4gb': (308, 158),
          'pack239-1gb': (84, 49), 'pack239-4gb': (348, 178),
          'line247-1gb': (83, 45), 'line247-4gb': (334, 177),
          'trit282-1gb': (90, 52), 'trit282-4gb': (372, 190)}
COPY_NAMES = {'planes233':70,'tile238':70,'pack239':62,'line247':64,'trit282':58}
BUILD_TRIALS = {f'{mode}-{gb}gb':f'{layout}-{gb}gb' for gb in (1,4)
                for mode,layout in (('tile242','tile238'),('pack242','pack239'))}
READ_TRIALS = {f'{mode}-{gb}gb':f'{layout}-{gb}gb' for gb in (1,4)
               for mode,layout in (('tile286','tile238'),('line286','line247'),('trit286','trit282'),
                                   ('duo290','tile238'),('cap304','tile238'))}
PAIRED = ('pair248','stage251','share253','index259')
GROUPING = {'group261': 1, 'parallel261': 2}
SIGNS = {'signs263': 1, 'iq2v263': 2}
AUTO265 = {'iq2v265':1, 'signs265':2, 'width265':3}
TRIALS = ('vote138', 'gate143', 'groups153', *PLANES, *BUILD_TRIALS, *READ_TRIALS,
          *PAIRED, *GROUPING, *SIGNS, *AUTO265)


class Invalid(ValueError):
    """Only predefined diagnostic strings may reach the console."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def automatic(line,mode):
    width = 2304 if mode==3 else 4096
    fields = re.fullmatch(rf'ds4: auto265 width={width} gate=([0-8]) down=([0-6]),([0-6]),([0-6]) mode={mode}',line)
    require(fields,'unexpected calibration width, CPU paths or selected IQ2 reader')
    return tuple(map(int,fields.groups()))


@dataclass(frozen=True)
class Startup:
    pinned: float
    lanes: tuple
    timeout: bool
    vote: int
    capacities: tuple
    build_us: int = 0
    pair_fma: int = 0
    readers: tuple = ()

    def summary(self):
        lanes = ' '.join(f'lane{i}={same}/20480,{diff:.3g},{rel:.3g}'
                         for i, (same, diff, rel) in enumerate(self.lanes, 1))
        caps = ','.join(map(str, self.capacities)) or 'none'
        suffix = f' copy_build_us={self.build_us}' if self.build_us else ''
        if self.pair_fma:
            suffix += f' paired_fma={self.pair_fma}'
        if self.readers:
            suffix += f' iq1={self.readers[0]} iq2_auto=' + ','.join(map(str,self.readers[1:]))
        return (f'pinned_gb_rounded={self.pinned:.1f} {lanes} pull_timeout={int(self.timeout)} '
                f'last_vote_marker={self.vote} selected_capacities={caps}'+suffix)


def inspect(lines, trial=None, profile=None, *, encoder=1, build_id=None, cap=None):
    """One complete process log. Accept a reported timing fallback only for inspection."""
    require(trial in (None, *TRIALS), 'unsupported trial')
    require((trial in READ_TRIALS) == (build_id is not None), 'missing or unexpected reader build ID')
    capped = trial in ('cap304-1gb','cap304-4gb') and bool(encoder)
    require(capped==(cap is not None),'missing or unexpected cap304 parameters')
    if capped:
        require(1<=cap[0]<=1000000 and cap[1] in (100,125,150,200),'invalid cap304 parameters')
    configured = limited = False
    trial = READ_TRIALS.get(trial,trial)
    seen_build = False
    build = trial in BUILD_TRIALS
    trial = BUILD_TRIALS.get(trial,trial)
    build_us = 0
    pinned, table, stream, timeout = None, False, False, False
    caches, vote, profile_seen = 0, 0, False
    planners, layers, capacities, checks = set(), set(), set(), {}
    copies_ready, projections = False, set()
    pair_ready, pair_fma = False, 0
    grouped = False
    signs = False
    readers = ()
    for raw in lines:
        line = raw.rstrip('\r\n')
        if build_id is not None and line.startswith('ds4: build '):
            require(not seen_build and pinned is None and not stream and
                    line == f'ds4: build {build_id} (Maya 1.2.35)', 'wrong, late or repeated reader build')
            seen_build = True
        if profile is not None and line.startswith(('ds4: expert profile', 'ds4: no expert profile')):
            require(not profile_seen and not pinned and not table and not stream
                    and line == 'ds4: expert profile ' + str(profile), 'wrong or repeated initial profile')
            profile_seen = True
        if line.startswith(("ds4: PCIe lane: reading a streamed expert failed",
                            "ds4: WARNING: pinning the CPU lane's experts in RAM failed",
                            "ds4: PCIe lane: the copied experts pinned", "ds4: PCIe lane: DS4_STREAM_")):
            raise Invalid('incompatible pinning, stream mode or expert read failure')
        if line.startswith("ds4: PCIe lane: pin by need"):
            m = PINNED.fullmatch(line)
            require(m and pinned is None and not stream, 'missing or repeated pin coverage')
            pinned = float(m[1])
            require(pinned > 0 and pinned == float(m[2]), 'incomplete reported pin coverage')
        elif line.startswith('ds4: rank131 table'):
            require(line == 'ds4: rank131 table ready' and not table and not stream, 'rank table unavailable or repeated')
            table = True
        elif line.startswith('ds4: cache123'):
            require(line == 'ds4: cache123 enabled' and table and not stream, 'unexpected cache state')
            caches += 1
        elif line.startswith('ds4: fixed planner 105'):
            fmt = line.removeprefix('ds4: fixed planner 105: ')
            require(fmt in FORMATS and fmt not in planners and caches == len(planners) + 1 and not stream,
                    'missing, repeated or unexpected planner class')
            planners.add(fmt)
        elif line.startswith('ds4: lane check'):
            m = CHECK.fullmatch(line)
            require(m and m[1] in planners and m[1] not in checks and not stream, 'invalid lane check or copy failure')
            same, diff, rel = int(m[2]), float(m[3]), float(m[4])
            require(same <= 20480 and math.isfinite(diff) and math.isfinite(rel) and
                    (same < 20480 or diff == rel == 0), 'invalid lane check values')
            checks[m[1]] = same, diff, rel
        elif re.match(r'ds4: PCIe lane: \d+ layers', line):
            require(STREAM.fullmatch(line) and not stream and pinned and table and caches == 2 and
                    set(checks) == set(FORMATS), 'unexpected GPU, reader count, calibration or incomplete setup')
            stream = True
        elif line.startswith("ds4: PCIe lane: the device's pull"):
            require(stream and line == TIMEOUT and not timeout, 'unexpected pull warning')
            timeout = True
        elif line.startswith('ds4: rank131 layer'):
            m = re.fullmatch(r'ds4: rank131 layer (\d{1,2})', line)
            require(stream and trial != 'vote138' and m and int(m[1]) < 40 and int(m[1]) not in layers,
                    'invalid or repeated ranked layer')
            layers.add(int(m[1]))
        elif line.startswith('ds4: auto265'):
            require(stream and trial in AUTO265 and not readers,'early, repeated or unexpected automatic IQ2 marker')
            readers = automatic(line,AUTO265[trial] if encoder else 0)
        elif line.startswith('ds4: signs263'):
            require(stream and trial in SIGNS and not signs and line == f'ds4: signs263 mode={SIGNS[trial]}',
                    'early, repeated or unexpected IQ2 marker')
            signs = True
        elif line.startswith('ds4: group261'):
            require(stream and trial in GROUPING and not grouped and line == f'ds4: group261 mode={GROUPING[trial]}',
                    'early, repeated or unexpected grouping marker')
            grouped = True
        elif line.startswith(tuple('ds4: '+name for name in PAIRED)):
            require(stream and trial in PAIRED, 'early or unexpected paired scales marker')
            if line==f'ds4: {trial} ready':
                require(not pair_ready and not layers, 'late or repeated paired scales setup')
                pair_ready = True
            else:
                marker = re.fullmatch(rf'ds4: {trial} selected n=(2304|5120) fma=([13])',line)
                require(pair_ready and marker and marker[1] not in projections and
                        pair_fma in (0,int(marker[2])), 'missing setup or inconsistent paired scales dispatch')
                projections.add(marker[1])
                pair_fma = int(marker[2])
        elif line.startswith('ds4: cap304'):
            require(capped,'unexpected cap304 marker')
            if line=='ds4: cap304 selected original rows':
                require(configured and copies_ready and not limited,'early or repeated copy limit')
                limited = True
            else:
                require(not configured and line==f'ds4: cap304 mbps={cap[0]} rate={cap[1]}',
                        'missing, repeated or wrong cap304 parameters')
                configured = True
        elif line.startswith('ds4: build242'):
            m = re.fullmatch(r'ds4: build242 table=([01]) us=([1-9]\d{0,11})',line)
            require(build and stream and not build_us and not layers and not copies_ready and m and
                    int(m[1])==encoder,'wrong or repeated copy encoder')
            build_us = int(m[2])
        elif line.startswith(tuple('ds4: '+name for name in COPY_NAMES)):
            require(stream and trial in PLANES, 'unexpected CPU copy marker')
            name = trial.partition('-')[0]
            full, mixed = PLANES[trial]
            size = (3*full + 2*mixed)*46080*COPY_NAMES[name]
            ready = f'ds4: {name} ready full={full} mixed={mixed} skipped=0 bytes={size}'
            if line == ready:
                require(not copies_ready and not layers and (not build or build_us), 'late or repeated CPU copy setup')
                copies_ready = True
            else:
                selected = re.fullmatch(rf'ds4: {name} selected (gate_up|down)', line)
                require(copies_ready and selected and selected[1] not in projections,
                        'missing, incomplete or repeated CPU copy setup or dispatch')
                projections.add(selected[1])
        elif line.startswith('ds4: vote138'):
            m = VOTE.fullmatch(line)
            require(stream and trial == 'vote138' and m and int(m[1]) == (1 if not vote else 256 if vote == 1 else vote + 256),
                    'unexpected vote marker, gap, reset or skip')
            vote = int(m[1])
        elif line.startswith(('maya ds4 ne143', 'maya ds4 groups153')):
            m = GATE.fullmatch(line) if trial == 'gate143' else GROUPS.fullmatch(line) if trial == 'groups153' else None
            require(stream and m and int(m[1]) not in capacities, 'unexpected dispatch or repeated capacity')
            if trial == 'groups153':
                require(0 < int(m[2]) < int(m[3]) and int(m[3]) in range(1920, 7681, 960),
                        'invalid paired launch dimensions')
            capacities.add(int(m[1]))
    require(build_id is None or seen_build, 'missing reader build marker, use --verbose')
    require(profile is None or profile_seen, 'no fixed initial profile')
    require(stream and (vote > 0 if trial == 'vote138' else len(layers) == 40), 'incomplete setup or routing markers')
    require(trial not in ('gate143', 'groups153') or capacities, 'no selected capacity')
    require(trial not in PLANES or len(projections) == 2, 'missing CPU copy dispatch')
    require(not capped or limited,'copy limit never used')
    require(trial not in PAIRED or len(projections)==2, 'missing paired scales dispatch')
    require(trial not in GROUPING or grouped, 'missing grouping dispatch')
    require(trial not in SIGNS or signs, 'missing IQ2 dispatch')
    require(trial not in AUTO265 or readers,'missing automatic IQ2 dispatch')
    return Startup(pinned, tuple(checks[f] for f in FORMATS), timeout, vote, tuple(sorted(capacities)),
                   build_us,pair_fma,readers)


def audit(paths, trial=None, profile=None, *, plan=None, cap=None):
    require(len(paths) in (1, 3), 'expected one log or three logs')
    reader = trial in READ_TRIALS
    require(reader == (plan is not None), 'specify --reader-plan only for a paired reader build')
    if reader:
        from maya_prepare import build_id, verify
        try:
            spec = verify(plan)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            raise Invalid('reader plan verification failed') from None
        require(spec['trial']==trial.split('-')[0], 'wrong reader plan')
    results, seen = [], set()
    for i, path in enumerate(paths):
        digest = hashlib.sha256()
        with path.open('rb') as f:
            def decoded():
                for raw in f:
                    digest.update(raw)
                    yield raw.decode('utf-8', 'replace')
            selected = len(paths)==1 or i==1
            control = 'stage251' if trial=='share253' else None
            if reader:
                flavor = spec['arms']['trial' if selected else 'control']['build']
                label = build_id(spec,flavor)
            else:
                label = None
            result = inspect(decoded(), trial if selected or reader or trial in BUILD_TRIALS or trial in AUTO265 else control,
                             profile, encoder=int(selected), build_id=label,cap=cap if selected else None)
        require(digest.digest() not in seen, 'reused process log')
        seen.add(digest.digest())
        results.append(result)
    if len(paths) == 3:
        require(not any(r.timeout for r in results), 'host pull timeout prevents a clean timing comparison')
        require(all((r.pinned, r.lanes) == (results[0].pinned, results[0].lanes) for r in results),
                'pin coverage or lane fingerprint changed')
        if trial=='share253':
            require(len({r.pair_fma for r in results})==1, 'paired scales FMA mode changed')
        if trial in AUTO265:
            left,middle,right = (r.readers for r in results)
            require(left==right and left[0]==middle[0],'IQ1 choice or IQ2 control changed')
            require(trial=='width265' or left==middle,'automatic IQ2 choice changed')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--log', type=Path)
    modes.add_argument('--compare', type=Path, nargs=3, metavar=('BEFORE', 'TRIAL', 'AFTER'))
    parser.add_argument('--trial', choices=TRIALS, help='require an additional dispatch marker for this trial')
    parser.add_argument('--fixed', type=Path, help='verify the 171 snapshot and exact profile marker')
    parser.add_argument('--reader-plan', type=Path, help='prepared reader tree to verify --verbose build IDs')
    parser.add_argument('--cap304',type=int,nargs=2,metavar=('MBPS','RATE'),help='expected trial MB/s and rate percent')
    args = parser.parse_args()
    try:
        profile = None
        if args.fixed:
            from maya_fixed171 import verify
            try:
                profile = verify(args.fixed)
            except (OSError, RuntimeError, ValueError):
                raise Invalid('fixed input verification failed') from None
        results = audit(args.compare or [args.log], args.trial, profile, plan=args.reader_plan,cap=args.cap304)
    except Invalid as exc:
        sys.exit('FAIL  ' + str(exc))
    except OSError:
        sys.exit('FAIL  cannot read process log')
    for i, result in enumerate(results, 1):
        print(f'process={i} {result.summary()}')
    if any(r.timeout for r in results):
        print('WARN  host pull timeout, incomplete stream timing')
    print('PASS  startup markers only, task quality and throughput require separate checks')


if __name__ == '__main__':
    main()
