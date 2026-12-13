import sys, os, numpy as np, cv2, engine
sys.path.insert(0,'/home/claude/lib')
import icon3d
from icon3d import *
from engine import save
import random
D='/home/claude/icons/node_modules/@material-symbols/svg-400/rounded/'
T=[ # file, icon, fill
('sub01_agents-mcp','hub',1),('sub02_image-generation','image',1),('sub03_vibecoding','code',0),('sub04_designer-role-ai','brush',1),
('sub05_redesigns','devices',1),('sub06_components','extension',1),('sub07_chat-commerce','shopping_cart',1),('sub08_dark-patterns','toggle_on',0),
('sub09_onboarding','route',1),('sub10_interface-details','touch_app',1),('sub11_design-systems','dashboard_customize',1),('sub12_process','autorenew',0),
('sub13_research-methods','search',0),('sub14_ai-research','science',1),('sub15_trust','favorite',1),('sub16_voice','mic',1),
('sub17_fonts','translate',1),('sub18_color','colors',1),('sub19_identity','badge',1),('sub20_3d-fx','deployed_code',1),
('sub21_sound-video','play_circle',1),('sub22_interactive-sites','web',1),('u1_sparkle','flare',1),('u2_window','window',1),('u3_paw','pets',1)]

ROT={'sub15_trust':(6,-22,4),'sub14_ai-research':(6,-24,6),'sub18_color':(6,-22,4),'sub08_dark-patterns':(6,-22,4),'sub06_components':(6,-22,4), # (x,y,z) degrees, varied but readable
'sub01_agents-mcp':(12,-28,8),'sub02_image-generation':(-10,30,-6),'sub03_vibecoding':(8,-32,0),'sub04_designer-role-ai':(-14,24,18),
'sub05_redesigns':(10,-30,-12),'sub06_components':(-12,34,10),'sub07_chat-commerce':(6,-26,-10),'sub08_dark-patterns':(-8,28,-16),
'sub09_onboarding':(14,-30,6),'sub10_interface-details':(-10,26,12),'sub11_design-systems':(12,-34,-6),'sub12_process':(-8,30,14),
'sub13_research-methods':(10,-26,-8),'sub14_ai-research':(-12,28,10),'sub15_trust':(8,-32,4),'sub16_voice':(-10,26,-14),
'sub17_fonts':(12,-28,10),'sub18_color':(-6,32,-18),'sub19_identity':(10,-24,8),'sub20_3d-fx':(-14,30,12),
'sub21_sound-video':(8,-28,-6),'sub22_interactive-sites':(-10,32,4),'u1_sparkle':(10,-26,14),'u2_window':(-8,30,-8),'u3_paw':(12,-28,12)}
PUFF={'sub08_dark-patterns':0.4,'sub15_trust':0.6}
ROT.update({'sub15_trust':(6,-22,4),'sub08_dark-patterns':(6,-22,4),'sub06_components':(8,-18,10),'sub18_color':(8,-26,6)})
def make(n,ic,fl,out,target=240):
    pf=PUFF.get(n,0); engine.NOSHADOW=bool(pf)
    g=None
    for mult in (1.0,None):
        engine.CUR_MULT[0]=mult if mult else m2
        g=np.asarray(render([icon(ic,style='rounded',fill=bool(fl),h=(pf or {'sub06_components':0.45}.get(n,0.22)),rd=0.03,rot=ROT[n],puff=pf)],f=((0.25,-0.2,-1) if pf else (0.3,-0.25,-1)),scale=0.0125,L=((-0.45,0.55,0.8) if pf else ((-0.8,0.45,0.35) if n=='sub06_components' else (-0.35,0.45,0.9)))),np.float32).reshape(360,640)
        ys,xs=np.where(g>0.08); size=max(ys.max()-ys.min(),(xs.max()-xs.min())*0.62)
        m2=1.0*size/target   # smaller multiplier = bigger? scale grows with mult -> object shrinks
    cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2
    dx=int(round((320-cx)/2))*2; dy=int(round((180-cy)/2))*2
    g=cv2.warpAffine(g,np.float32([[1,0,dx],[0,1,dy]]),(640,360))
    save(np.clip(g,0,1),out)
if __name__=='__main__':
    os.makedirs('out5',exist_ok=True)
    for n,ic,fl in T:
        make(n,ic,fl,f'out5/{n}.png'); print(n,flush=True)
