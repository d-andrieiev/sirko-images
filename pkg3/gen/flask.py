import sys; sys.path.insert(0,'/home/claude/lib')
import numpy as np, cv2, engine
from engine import *
from scenes2 import cy,to,co,bx
def rad(y): return 1.1*(1.5-y)/3.0
LV=-0.15
def flask():
    top=bx((0,1.7+0.0,0),(3,1.0,3),0,(0,0,0),0)           # box occupying y 0.7..2.7
    low=bx((0,LV+1.0+0,0),(3,1.0,3),0,(0,0,0),0)          # y LV..LV+2  (removes upper)
    mid=bx((0,LV-1.0,0),(3,1.0,3),0,(0,0,0),0)            # y LV-2..LV (removes lower)
    marks_l=[bx((0,y,rad(y)),(0.36,0.03,0.12),0,(0,0,0),0) for y in (-1.0,-0.7,-0.45)]
    marks_g=[bx((0,y,rad(y)),(0.36 if k%2 else 0.24,0.03,0.12),0,(0,0,0),0) for k,y in enumerate((0.0,0.22,0.44))]
    liquid=co((0,0,0),1.1,3.0,1.0,(0,0,0)); liquid['cut']=[top,low]+marks_l
    glass=co((0,0,0),1.1,3.0,0.5,(0,0,0)); glass['cut']=[top,mid]+marks_g
    neck=cy((0,1.05,0),0.3,0.36,0.5,(0,0,0),(),0.02)
    lip=to((0,1.42,0),0.34,0.09,0.6,(0,0,0))
    foot=to((0,-1.4,0),1.0,0.14,1.0,(0,0,0))
    return [liquid,glass,neck,lip,foot]
def make(out,ang=-8):
    engine.NOSHADOW=False
    def rend(m):
        engine.CUR_MULT[0]=m
        g=np.asarray(render(flask(),f=(0.28,-0.18,-1),scale=0.0125,L=(-0.45,0.55,0.8)),np.float32).reshape(360,640)
        return cv2.warpAffine(g,cv2.getRotationMatrix2D((320,180),ang,1.0),(640,360))
    g=rend(1.0); ys,xs=np.where(g>0.08); size=max(ys.max()-ys.min(),(xs.max()-xs.min())*0.62)
    g=rend(size/250); ys,xs=np.where(g>0.08)
    cx=(xs.min()+xs.max())/2; cy_=(ys.min()+ys.max())/2
    g=cv2.warpAffine(g,np.float32([[1,0,int(round((320-cx)/2))*2],[0,1,int(round((180-cy_)/2))*2]]),(640,360))
    save(np.clip(g,0,1),out)
if __name__=='__main__': make('flask.png')
