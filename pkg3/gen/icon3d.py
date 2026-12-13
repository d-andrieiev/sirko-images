import numpy as np, cv2, cairosvg, io, engine
from engine import *
E=1.6   # half extent of icon square in world units
def load_icon(name, style='sharp', fill=False, res=512):
    p=f'/home/claude/icons/node_modules/@material-symbols/svg-400/{style}/{name}{"-fill" if fill else ""}.svg'
    png=cairosvg.svg2png(url=p,output_width=res,output_height=res)
    a=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_UNCHANGED)[:,:,3]
    m=(a>127).astype(np.uint8)
    din=cv2.distanceTransform(m,cv2.DIST_L2,5); dout=cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    sd=(dout-din).astype(np.float32)*(2*E/res)
    return sd
_orig=engine.sdf1
def sdf1(o,P):
    if o['k']!='img': return _orig(o,P)
    q=(P-o['p'])@o['M']; sd=o['sd']; res=sd.shape[0]
    u=((q[:,0]/E+1)/2*res-0.5).astype(np.float32); v=((-q[:,1]/E+1)/2*res-0.5).astype(np.float32)
    n=len(u); W=512; rows=(n+W-1)//W; pad=rows*W-n
    uu=np.pad(u,(0,pad)).reshape(rows,W); vv=np.pad(v,(0,pad)).reshape(rows,W)
    d2=cv2.remap(sd,uu,vv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float(sd.max())).ravel()[:n]
    h=o['h']; rd=o.get('rd',0.0); R=o.get('puff',0)
    if R>0:
        dd=np.clip(-d2,0,R); zm=h*np.sqrt(np.clip(1-(1-dd/R)**2,0,1))
        az=np.abs(q[:,2])
        return np.where(d2>0,np.hypot(d2,az),(az-zm)*0.6)
    w=d2+rd; y=np.abs(q[:,2])-h+rd
    return np.minimum(np.maximum(w,y),0)+np.hypot(np.maximum(w,0),np.maximum(y,0))-rd
engine.sdf1=sdf1
def icon(name,h=0.35,al=1.0,rot=(0,0,0),rd=0.04,style='sharp',fill=False,p=(0,0,0),puff=0):
    return O('img',p,al,rot,(),sd=load_icon(name,style,fill),h=h,rd=rd,puff=puff)
