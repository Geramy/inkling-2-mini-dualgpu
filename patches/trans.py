import sys
prev=None
rows=[]
for line in open("/root/tp/sweep_vram.log"):
    p=line.split()
    if len(p)!=3: continue
    cur=(p[1],p[2])
    if cur!=prev:
        rows.append((p[0], int(p[1])/2**20, int(p[2])/2**20))
        prev=cur
t0=int(rows[0][0]) if rows else 0
for r in rows:
    print(f"t+{int(r[0])-t0:5d}s  card0={r[1]:10.1f} MiB  card2={r[2]:10.1f} MiB")
print("transitions:", len(rows))
