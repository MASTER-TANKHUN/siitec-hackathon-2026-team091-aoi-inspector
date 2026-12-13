"""Astra side lamp. Independent renderer. All inputs and outputs are RGB."""
import cv2 as cv
import numpy as np

PAL = ("red","green","blue","white")
TARGET = np.array([.28,.33,.65,.33])   # phone dose readings in encoded desk RGB, white scenario
DWELL = np.array([.300,.335,.334])     # measured part of the cycle
COLOURS = np.vstack((np.eye(3),np.ones(3))).astype(np.float32)
Y,X = np.indices((480,640),dtype=np.float32)
GRID = np.float32([[0,0],[1,0],[1,1],[0,1]])


def lin(x):
    return np.where(x <= .04045,x/12.92,((x+.055)/1.055)**2.4)


def enc(x):
    return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)


def solve(near,far,target):
    # Unclipped virtual brown desk sample in the dominant encoded channel.
    # Infeasible pairs are recorded rather than fitted to a detector outcome.
    def response(dose):
        return float(enc(lin(near)*(1+dose))/enc(lin(near)*(1+dose*far))-1)
    high=1./lin(near)-1.
    possible=response(high)>=target
    if not possible:
        return float(lin(near*(1.+target))/lin(near)-1.),False
    lo=0.
    for _ in range(24):   # single-precision root, not a classifier search
        mid=(lo+high)/2
        if response(mid)<target: lo=mid
        else: high=mid
    return (lo+high)/2,True


def gains(drop,step,sequence=(0,1,2,3)):
    state=np.ones(3)
    for j in list(sequence)*2+list(sequence[:sequence.index(step)+1]):
        goal=1.-drop*(1.-COLOURS[j])
        state=goal+(state-goal)*np.exp(-(DWELL[j%3] if j<3 else .30)/.30)
    # Half dwell update from previous plateau instead of full current dwell.
    goal=1.-drop*(1.-COLOURS[step])
    return (goal+(state-goal)*np.exp((DWELL[step%3] if step<3 else .30)/.60)).astype(np.float32)


def jpeg(a,quality):
    ok,buf=cv.imencode('.jpg',a,[cv.IMWRITE_JPEG_QUALITY,int(quality)])
    if not ok: raise RuntimeError('JPEG failed')
    return cv.imdecode(buf,cv.IMREAD_UNCHANGED)


def scene(rgb,rng,index,stationary=False):
    h,w=rgb.shape[:2]
    a=rgb.astype(np.float32)/255
    y=a.mean(2,keepdims=True)
    a=y+(a-y)*rng.uniform(.65,1.)
    a=np.clip(a*rng.uniform(.88,1.12,3).astype(np.float32),0,1)**rng.uniform(.75,1.25)
    p=int(.08*w)
    card=np.full((h+2*p,w+2*p,3),rng.uniform(.85,1.),np.float32)
    card[p:p+h,p:p+w]=.03+.92*a
    H,W=card.shape[:2]
    # Same pose for both members of a swap. No search for a favourable angle.
    ang=np.deg2rad(rng.uniform(-10,10) if stationary else rng.uniform(0,360))
    rot=np.float32([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
    quad=(GRID-.5)*[1.,H/W]@rot
    size=min(365 if stationary else rng.uniform(250,600),*(np.array([608.,456.])/np.ptp(quad,axis=0)))
    quad*=size
    side=np.max(np.abs(quad),axis=0)
    centre=np.array([290,219]) if stationary else rng.uniform(side,[640.,480.]-side)
    quad=np.float32(quad+centre+rng.normal(0,.02*size*H/W,(4,2)))
    P=cv.getPerspectiveTransform(GRID*np.float32([W,H]),quad)
    desk=rng.uniform(.85,1)*rng.uniform(.97,1,3)
    picture=cv.warpPerspective(card,P,(640,480),borderValue=tuple(desk))
    i=index%4
    a,b=quad[i],quad[(i+1)%4]
    mid=.5*(a+b)
    tangent=(b-a)/np.linalg.norm(b-a)
    normal=np.array([tangent[1],-tangent[0]])
    alt=size*rng.uniform(.5,2.)/np.sqrt(2)
    lamp=mid+alt*normal
    # For an outward edge normal, the perpendicular foot is the nearest point.
    def rel(x,y):
        return (2.*alt**2/((x-lamp[0])**2+(y-lamp[1])**2+alt**2))**1.5
    field=rel(X,Y).astype(np.float32)
    opp=.5*(quad[(i+2)%4]+quad[(i+3)%4])
    far=float(rel(*opp))
    drop=rng.uniform(0,.30)
    light=1.-.25*rng.random()*np.hypot(X-rng.uniform(0,640),Y-rng.uniform(0,480))/800.
    light*=rng.uniform(.8,1.15)
    blur=rng.uniform(.3,1.3)
    noise=rng.normal(0,rng.uniform(.005,.025),picture.shape).astype(np.float32)
    q=int(rng.integers(55,90))
    src=lin(picture)
    def render(col=None,stress=False,cycle=False):
        k=0.
        feasible=True
        adjustment=np.ones(3,np.float32)
        channel=3 if col is None else col
        # The near desk reflects less blue than red. Use the neutral control wood reflectance.
        near=[124,81,43,81][channel]/255.
        if col is not None:
            dose,feasible=solve(near,far,TARGET[col])
            k=2. if stress else dose
            adjustment=gains(drop,col,(0,1,2) if cycle else (0,1,2,3))
        x=src*(1.+field[:,:,None]*np.float32(k)*COLOURS[channel])*adjustment
        frame=enc(x)*light[:,:,None]
        frame=cv.GaussianBlur(frame,(0,0),blur)+noise
        obs=float(enc(lin(near)*(1+k))/enc(lin(near)*(1+k*far))-1)
        frame=jpeg(np.clip(frame*255,0,255).astype('uint8'),q)
        meta=dict(colour=PAL[col] if col is not None else 'room',stress=stress,k=k,dose_ok=bool(feasible),
                  ordered=bool(col is None or dose<2),desk_response=obs,far=far,drop=drop,gain=adjustment.tolist(),
                  lamp=[*lamp.tolist(),float(alt)],corners=quad.tolist(),phase=cycle,quality=q)
        return frame,meta
    return render

