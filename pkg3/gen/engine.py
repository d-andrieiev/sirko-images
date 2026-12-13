import numpy as np
from PIL import Image, ImageFilter
import cairosvg
W,H,B=1280,720,4; lw,lh=W//B,H//B; RW,RH=640,360
bayer=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]); thr=(bayer+0.5)/16
CUR_MULT=[1.0]
def nrm(v): v=np.array(v,float); return v/np.linalg.norm(v)
def rotm(r):
    rx,ry,rz=np.radians(r)
    Rx=np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry=np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz=np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    return Rz@Ry@Rx
def O(k,p=(0,0,0),a=0.9,rot=(0,0,0),cut=(),**kw):
    d=dict(k=k,p=np.array(p,float),a=a,M=rotm(rot),cut=list(cut)); d.update(kw); return d
def sdf1(o,P):
    q=(P-o['p'])@o['M']   # R^T applied (row-vector @ R == R^T q)
    k=o['k']
    if k=='sphere': return np.linalg.norm(q,axis=1)-o['r']
    if k=='ell':
        s=np.array(o['s']); return (np.linalg.norm(q/s,axis=1)-1)*s.min()
    if k=='box':
        r=o.get('rd',0.0); s=np.array(o['s'])-r
        d=np.abs(q)-s; return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(1),0)-r
    if k=='cyl':
        w=np.hypot(q[:,0],q[:,2])-o['r']; y=np.abs(q[:,1])-o['h']
        return np.minimum(np.maximum(w,y),0)+np.hypot(np.maximum(w,0),np.maximum(y,0))-o.get('rd',0)
    if k=='torus':
        return np.hypot(np.hypot(q[:,0],q[:,2])-o['R'],q[:,1])-o['r']
    if k=='cone':
        r,h=o['r'],o['h']; w=np.hypot(q[:,0],q[:,2])
        ds=(w*h+r*(q[:,1]-h/2))/np.hypot(h,r); db=-q[:,1]-h/2
        return np.maximum(ds,db)
    if k=='poly':
        pts=o['pts']; xy=q[:,:2]; d=np.full(len(q),-1e9)
        for i in range(len(pts)):
            a=np.array(pts[i]);b=np.array(pts[(i+1)%len(pts)]);e=b-a;n=np.array([e[1],-e[0]])/np.linalg.norm(e)
            d=np.maximum(d,(xy-a)@n)
        return np.maximum(d,np.abs(q[:,2])-o['h'])
    if k=='cap':
        a=np.array(o['p0']);b=np.array(o['p1']);ab=b-a
        t=np.clip(((P-a)@ab)/(ab@ab),0,1); return np.linalg.norm(P-(a+t[:,None]*ab),axis=1)-o['r']
def sdf(o,P):
    d=sdf1(o,P)
    for c in o['cut']: d=np.maximum(d,-sdf1(c,P))
    return d
def mapf(objs,P):
    best=np.full(len(P),1e9); idx=np.zeros(len(P),int)
    for i,o in enumerate(objs):
        d=sdf(o,P); m=d<best; best=np.where(m,d,best); idx=np.where(m,i,idx)
    return best,idx
def blur(g,r):
    im=Image.fromarray((np.clip(g,0,1).reshape(RH,RW)*255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)),float).ravel()/255
def render(objs,f=(0.18,-0.42,-1),scale=0.0125,L=(-0.5,0.8,0.45),floor=None,center=(0,0,0),glowk=0.3,fall=None):
    scale=scale*0.85*CUR_MULT[0]
    f=nrm(f); r=nrm(np.cross(f,[0,1,0])); u=np.cross(r,f); L=nrm(L)
    ys,xs=np.mgrid[0:RH,0:RW].astype(float)
    sx=(xs.ravel()-RW/2)*scale; sy=-(ys.ravel()-RH/2)*scale
    o0=np.array(center)-f*20+r*sx[:,None]+u*sy[:,None]
    N=len(o0); t=np.zeros(N); hit=np.zeros(N,bool); act=np.arange(N)
    tfl=np.full(N,np.inf)
    if floor is not None:
        tf=(floor-o0[:,1])/f[1]; tfl=np.where(tf>0,tf,np.inf)
    for it in range(90):
        if len(act)==0:break
        P=o0[act]+t[act,None]*f
        d,_=mapf(objs,P)
        h=d<2e-3
        hit[act[h]]=True
        t[act]+=d*0.9
        keep=(~h)&(t[act]<40)&(t[act]<tfl[act])
        act=act[keep]
    g=np.zeros(N)
    hi=np.where(hit)[0]
    P=o0[hi]+t[hi,None]*f
    d0,idx=mapf(objs,P)
    e=2e-3; Nn=np.zeros((len(hi),3))
    for ax in range(3):
        dv=np.zeros(3); dv[ax]=e
        Nn[:,ax]=mapf(objs,P+dv)[0]-mapf(objs,P-dv)[0]
    Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-9
    lam=np.clip(Nn@L,0,1)
    # shadows
    ts=np.full(len(hi),0.05); lit=np.ones(len(hi),bool); a2=np.arange(len(hi))
    Q=P+Nn*0.02
    for it in range(0 if globals().get('NOSHADOW') else 40):
        if len(a2)==0:break
        dd,_=mapf(objs,Q[a2]+ts[a2,None]*L)
        blocked=dd<2e-3
        lit[a2[blocked]]=False
        ts[a2]+=np.maximum(dd,0.03)
        a2=a2[(~blocked)&(ts[a2]<12)]
    alb=np.array([o['a'] for o in objs])[idx]
    g[hi]=0.02+alb*(0.10+0.90*lam)*np.where(lit,1.0,0.22)
    mask=hit.astype(float)
    if floor is not None:
        mf=(~hit)&np.isfinite(tfl)
        fi=np.where(mf)[0]
        P=o0[fi]+tfl[fi,None]*f
        cx,cz=(fall or (4.0,3.0))
        rr=np.hypot((P[:,0]-center[0])/cx,(P[:,2]-center[2])/cz); fl=np.clip(1-rr,0,1)**1.6
        ts=np.full(len(fi),0.05); lit=np.ones(len(fi),bool); a2=np.arange(len(fi)); Q=P+np.array([0,0.02,0])
        for it in range(40):
            if len(a2)==0:break
            dd,_=mapf(objs,Q[a2]+ts[a2,None]*L)
            bl=dd<2e-3; lit[a2[bl]]=False; ts[a2]+=np.maximum(dd,0.03); a2=a2[(~bl)&(ts[a2]<14)]
        g[fi]=np.clip(0.34*fl*(0.12+0.88*lit)-0.02,0,1)
    g=np.maximum(g,0)
    g=g+np.clip(blur(mask*(g>0.3),10)*glowk-0.03,0,1)*(1-mask)
    return g
def dither(g):
    g=np.clip(g,0,1).reshape(RH,RW)
    small=np.asarray(Image.fromarray((g*255).astype(np.uint8)).resize((lw,lh),Image.BOX),dtype=np.float32)/255
    t=np.tile(thr,(lh//4+1,lw//4+1))[:lh,:lw]
    return ((small>t)*255).astype(np.uint8)
_logo=None
def add_logo(im,svg='Union.svg',w=80):
    global _logo
    h=round(w*1443/1500)
    if _logo is None:
        cairosvg.svg2png(url=svg,write_to='/tmp/union.png',output_width=w*4,output_height=h*4)
        a=Image.open('/tmp/union.png').convert('RGBA').getchannel('A').resize((w,h),Image.LANCZOS)
        _logo=np.asarray(a)>127
    x0=W-60-w;y0=H-60-h
    im[y0:y0+h,x0:x0+w]=np.where(_logo,255,0)
    return im
def save(g,name):
    g=np.clip(np.clip(g*1.3,0,1)**0.85,0,1)
    im=dither(g); im=np.kron(im,np.ones((B,B),np.uint8)); im=add_logo(im)
    Image.fromarray(im).save(name)
