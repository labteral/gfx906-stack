# whcmp.py BASE.txt OTHER.txt -- argmax agreement between two --window-hashes files (per-position argmax columns);
# prints the agreement ratio and the first mismatching positions.  Identical files = bit-exact parity.
import sys
def load(f):
    d={}
    for l in open(f):
        p=l.split(); pos=int(p[1]); am=list(map(int,p[4:]))
        for i,a in enumerate(am): d.setdefault(pos+i,a)
    return d
a=load(sys.argv[1]); b=load(sys.argv[2]); com=sorted(set(a)&set(b))
agree=sum(a[k]==b[k] for k in com)
print(f"{sys.argv[2]}: argmax agreement {agree}/{len(com)} = {agree/len(com):.4f}; first mismatch positions {[k for k in com if a[k]!=b[k]][:8]}")
