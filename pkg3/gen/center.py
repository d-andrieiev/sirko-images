import sys, numpy as np, cv2, engine
from engine import save
import scenes2, scenes3
def run(n, out):
    if n in scenes3.N:
        engine.CUR_MULT[0]=scenes3.M3.get(n[:5],1.0); fn=scenes3.N[n]
    else:
        engine.CUR_MULT[0]=scenes2.MULT.get(n[:5],1.0); fn=scenes2.S[n]
    g=np.asarray(fn(),dtype=np.float32).reshape(360,640)
    ys,xs=np.where(g>0.08)
    cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2
    dx=int(round((320-cx)/2))*2; dy=int(round((180-cy)/2))*2
    r=cv2.warpAffine(g,np.float32([[1,0,dx],[0,1,dy]]),(640,360))
    save(np.clip(r,0,1),out); print(n,dx,dy)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
