"""Direct numerical translation of run_problem.m (published mm/m coordinates)."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist


def normalize(v):
    with np.errstate(invalid="ignore",divide="ignore"):
        return v/np.linalg.norm(v,axis=-1,keepdims=True)


def kernel(x,y,length):
    return np.exp(1.)**2*np.exp(-cdist(x,y)**2/(2*length**2))


def coefficients(L,values):
    z=solve_triangular(L,values,lower=True)
    return solve_triangular(L.T,z,lower=False)


class Acquisition:
    def __init__(self,registered):
        self.rng=np.random.RandomState(5489)
        self.X=registered*.001
        self.Y=np.zeros(4)
        self.refit()
        self.anchor=registered.copy()
        self.connectivity=[np.zeros(4)]
        self.gamma=[np.zeros(4)]
        self.history_count=1
        self.recent=np.empty((0,3))
        self.clusters=np.zeros((4,5,3))
        self.previous=registered.copy()
        self.motion=None

    def refit(self):
        K=kernel(self.X,self.X,.08)
        self.L=cholesky(K+.3**2*np.eye(len(self.X)),lower=True)
        self.alpha=coefficients(self.L,self.Y-1.)

    def append(self,new,labels):
        self.X=np.vstack((self.X,.001*new))
        self.Y=np.r_[self.Y,labels]
        self.refit()

    def feedback(self,s,initial,fresh):
        points=s["points"]
        if fresh:
            self.motion=normalize(points-self.previous)
            self.previous=points.copy()
            self.perturb=~s["live"].copy()
            for i in range(4):
                if s["live"][i]:
                    old=self.clusters[i].mean(axis=0)
                    self.clusters[i,:-1]=self.clusters[i,1:]
                    self.clusters[i,-1]=points[i]
                    if np.linalg.norm(old-self.clusters[i].mean(axis=0))<5:
                        self.perturb[i]=True
        else:
            self.perturb=np.zeros(4,dtype=bool)
        if initial:
            self.new=points.copy()
            self.append(self.new,np.zeros(len(points)))
            self.recent=points.copy()
            self.perturb[:]=False
            # run_problem.m draws this even when the physical motion feedback supersedes it.
            self.last_direction=normalize(self.rng.rand(12).reshape(4,3,order="F")-.5)
            for i in range(4):
                n=s["normals"][i]
                self.last_direction[i]-=np.dot(self.last_direction[i],n)*n
            return
        contacts=s["segment"] if len(s["segment"]) else points.copy()
        if len(self.recent)>=100:
            nearest=cdist(self.recent,contacts).min(axis=0)
            remove=np.argsort(nearest,kind="stable")[:10]
            contacts=np.delete(contacts,remove,axis=0)
        self.new=np.vstack((contacts,s["centers"]))
        self.append(self.new,np.r_[np.zeros(len(contacts)),np.ones(4)])
        self.recent=np.vstack((self.recent,points))[-100:]
        # The original publishes these normals after assimilating the packet.
        for point in s["centers"]:
            Ks=kernel(self.X,point[None]*.001,.08)[:,0]
            grad=(-1/.08**2)*Ks[:,None]*(point*.001-self.X)
            normalize(self.alpha@grad)

    def direction(self,normals):
        idx=self.history_count-1
        if len(self.new)==4:
            self.anchor=self.new.copy()
            next_values=np.zeros(4)
            for i in range(4):
                K=kernel(self.X,self.anchor[i,None],.08)
                next_values[i]=.2*K.mean()+.8*self.connectivity[idx][i]
            self.connectivity.append(next_values)
            self.history_count+=1
        next_gamma=np.zeros(4)
        directions=np.zeros((4,3))
        for i in range(4):
            x=self.anchor[i]
            for_std=np.argsort(cdist(x[None],self.X)[0],kind="stable")[:20]
            desired=np.clip((np.linalg.norm(np.std(self.X[for_std],axis=0,ddof=1))/.1)**6,0.,1.)
            growth=max(self.connectivity[idx][i]-self.connectivity[idx-1][i],0.) if idx else 0.
            g=np.clip(self.gamma[idx][i]-10*growth*(self.gamma[idx][i]-desired),0.,1.)
            next_gamma[i]=g
            length=(1-g)*.2+g*.04
            nearby=np.argsort(cdist(x[None],self.X)[0],kind="stable")[:min(100,len(self.X))]
            train=self.X[nearby]
            K=kernel(train,train,length)
            L=cholesky(K+.3**2*np.eye(len(train)),lower=True)
            alpha=coefficients(L,self.Y[nearby]-1.)
            Ks=kernel(train,x[None],length)[:,0]
            dK=(-1/length**2)*Ks[:,None]*(x-train)
            n=alpha@dK
            n=normals[i]
            n=np.ones(3) if np.linalg.norm(n)<1e-6 else normalize(n)
            beta=coefficients(L,dK)
            v=-2.*Ks@beta
            tangent=v-np.dot(v,n)*n
            if np.linalg.norm(tangent)<1e-6:
                if self.history_count<2:
                    tangent=np.ones(3)
                else:
                    draw=normalize(self.rng.rand(3)+self.rng.rand(3))
                    tangent=draw-np.dot(draw,n)*n
            directions[i]=normalize(tangent)
        if len(self.gamma)==idx+1:
            self.gamma.append(next_gamma)
        else:
            self.gamma[idx+1]=next_gamma
        prior=self.motion if self.motion is not None else self.last_direction
        directions=normalize(directions)
        cone=np.pi/6
        for i in range(4):
            if directions[i]@prior[i]<np.cos(cone):
                axis=normalize(np.cross(prior[i],directions[i]))
                directions[i]=(np.cos(cone)*prior[i]+np.sin(cone)*np.cross(axis,prior[i])
                               +(1-np.cos(cone))*(axis@prior[i])*axis)
            directions[i]=normalize(directions[i])
            if self.perturb[i]:
                directions[i]*=3
        if np.isnan(directions).any():
            directions[:]=0.
        self.last_direction=directions.copy()
        return directions

    def retry(self,direction,counter):
        rand=self.rng.rand(12).reshape(4,3,order="F")
        return normalize(direction*rand+1e-4)*np.exp(counter)
