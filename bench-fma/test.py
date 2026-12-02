import ctypes as c, statistics as s, random, math
fp=c.POINTER(c.c_float)
libs=[c.CDLL('./'+v+'.so') for v in ('third_party','candidate')]
for l in libs:
 l.bench.argtypes=[fp,fp,c.c_int,c.c_int,c.c_int]; l.bench.restype=c.c_double
libs[0].accuracy.argtypes=[c.c_void_p,c.c_void_p]
libs[0].accuracy(libs[0].evaluate,libs[1].evaluate)
r=random.Random(42)
for d in [128,512,2048,32000,51865]:
 rows=8
 n=d*rows
 x=(c.c_float*n)(*(r.gauss(0,5) for _ in range(n)))
 y=[(c.c_float*n)() for _ in libs]
 for l,out in zip(libs,y):l.bench(x,out,d,rows,2)
 ref=[]
 for i in range(0,n,d):
  e=[math.exp(v) for v in x[i:i+d]]; den=sum(e);ref.extend(v/den for v in e)
 errs=[max(abs(a-b) for a,b in zip(ref,out)) for out in y]
 reps=max(5,4000000//n)
 ratios=[];ts=[[],[]]
 for j in range(16):
  for h in ([0,1] if j%2==0 else [1,0]):
   ts[h].append(libs[h].bench(x,y[h],d,rows,reps))
  ratios.append(ts[0][-1]/ts[1][-1])
 print('depth',d,'median_ns_per_value',[round(s.median(v)*1e9/n/reps,3) for v in ts],'speedup median/IQR',round(s.median(ratios),4),[round(z,4) for z in s.quantiles(ratios)[::2]],'max_abs_prob_error',errs,flush=True)
