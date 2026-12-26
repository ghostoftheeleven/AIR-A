"""B1.3 B adapter in local U,V,Z mm. Read project input only."""
import sys
from pathlib import Path
import trimesh as tr
import numpy as np
root=Path('/home/speedy/develop/AIR-A')
sys.dont_write_bytecode=True
sys.path.insert(0,str(root))
from prototype import geometry as g,layout as b
sector=b.Sector()
end=sector.port('flank')
z0=(b.PLATE_Z0+b.PLATE_Z1)*.5
x0=(end.place(-b.FRAME_W/2,sector.transition,0)[0]+end.place(b.FRAME_W/2,sector.seal,0)[0])*.5
v0=b.FAN_V-b.BASE
def meshB():
    B=tr.load_mesh(root/'output/bench/mechanical/stl/B.stl')
    B.apply_transform(np.array([[1,0,0,x0],[0,0,-1,v0],[0,1,0,z0],[0,0,0,1]]))
    assert np.allclose(B.bounds,[np.minimum(end.place(-106,sector.transition,0),[-66,end.place(-106,sector.seal,0)[1],-82]),[end.place(106,sector.seal,0)[0],v0,66]],atol=1e-3),B.bounds
    return B
def pointset(B,uv):
    # Restrict vertical ray tests to upper adapter wall via barycentric projections.
    tri=B.triangles
    tri=tri[(tri[:,:,2].min(axis=1)>5)&(np.all(tri[:,:,:2].max(axis=1)>=uv.min(axis=0),axis=1))&(np.all(tri[:,:,:2].min(axis=1)<=uv.max(axis=0),axis=1))]
    a=tri[:,0];x=tri[:,1]-a;y=tri[:,2]-a
    det=x[:,0]*y[:,1]-x[:,1]*y[:,0]
    ix=np.abs(det)>1e-10
    a,x,y,det=a[ix],x[ix],y[ix],det[ix]
    normals=np.cross(x,y)[:,2]
    out=np.zeros((len(uv),2))
    for start in range(0,len(uv),max(1,150000//len(a))):
        uv0=uv[start:start+max(1,150000//len(a))]
        d=uv0[:,None,:]-a[None,:,:2]
        ax=(d[:,:,0]*y[:,1]-d[:,:,1]*y[:,0])/det
        ay=(x[:,0]*d[:,:,1]-x[:,1]*d[:,:,0])/det
        interior=(ax>=-2e-8)&(ay>=-2e-8)&(ax+ay<=1+2e-8)
        ii,jj=np.where(interior)
        out[ii+start,(normals[jj]>0).astype(int)]=a[jj,2]+ax[ii,jj]*x[jj,2]+ay[ii,jj]*y[jj,2]
    return out
