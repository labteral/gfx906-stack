# ggufsz.py FILE.gguf -- minimal GGUF v3 reader: prints the metadata, the bytes per tensor kind and type (summed over
# layers, largest first) and the tensors of layers 0 and 3; used for the bytes-per-window roofline estimates.
import struct, sys, collections, re
BS = {0:(1,4),1:(1,2),8:(32,34),2:(32,18),3:(32,20),6:(32,22),7:(32,24),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),22:(256,82),23:(256,136),29:(256,56),30:(1,2),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8)}
TN = {0:'F32',1:'F16',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K',23:'IQ4_XS',30:'BF16',2:'Q4_0',6:'Q5_0',7:'Q5_1'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
def rstr(f): n,=rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def rval(f,t):
    if t in (0,1): return rd(f,'b' if t==1 else 'B')[0]
    m={2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    if t in m: return rd(f,m[t])[0]
    if t==8: return rstr(f)
    if t==9:
        at,=rd(f,'I'); n,=rd(f,'Q'); return [rval(f,at) for _ in range(n)] if n<64 else ([rval(f,at) for _ in range(n)] and f'<arr {n}>')
def load(p):
    f=open(p,'rb'); assert f.read(4)==b'GGUF'; v,=rd(f,'I'); nt,nkv=rd(f,'QQ'); kv={}
    for _ in range(nkv):
        k=rstr(f); t,=rd(f,'I'); kv[k]=rval(f,t)
    ts=[]
    for _ in range(nt):
        n=rstr(f); nd,=rd(f,'I'); dims=rd(f,'Q'*nd); t,=rd(f,'I'); off,=rd(f,'Q')
        ne=1
        for d in dims: ne*=d
        be,bb=BS.get(t,(1,0)); ts.append((n,TN.get(t,str(t)),dims,ne//be*bb))
    return kv,ts
kv,ts=load(sys.argv[1])
for k,v in kv.items():
    if not k.startswith('tokenizer') and not isinstance(v,list): print(k,'=',v)
agg=collections.defaultdict(int); per0=[]; types=collections.Counter()
for n,t,d,b in ts:
    m=re.match(r'blk\.(\d+)\.(.*)',n)
    key = m.group(2) if m else n
    agg[(key,t)]+=b
tot=0
for (k,t),b in sorted(agg.items(), key=lambda x:-x[1]):
    tot+=b; print(f"{k:45s} {t:7s} {b/2**20:10.1f} MiB")
print("total", tot/2**30, "GiB")
for L in (0,3):
    print("layer",L)
    for n,t,d,b in ts:
        if n.startswith(f'blk.{L}.'): print("  ",n,t,d,b)
