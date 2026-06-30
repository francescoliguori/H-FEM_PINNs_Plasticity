"""
Physics-Informed Neural Network for element-level elastoplastic integration
Author: Fedele Morrone, Francesco Salvatore Liguori
Date: 30/06/2026
--------------------------------------------------------------------------
"""

import os
import sys
print(sys.executable)
import numpy as np
import torch
import matplotlib.pyplot as plt
from  torch.autograd import grad
import time
import torch.optim as optim
from scipy.io import loadmat
from scipy.io import savemat
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import random_split
import math
from numpy.linalg import inv
import random

def choicedevice(dvc=None):
    if not dvc:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device=torch.device(dvc)
    if device.type == "cuda":
        torch.backends.cudnn.enabled = True
    print("Device:", device)

    return device


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class IndexedTensorDataset(torch.utils.data.Dataset):

    def __init__(self, X):
        self.X = X


    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], idx

class ConcatenateLayer(torch.nn.Module):
    def __init__(self, dim=1):
        super(ConcatenateLayer, self).__init__()
        self.dim = dim

    def forward(self, x1, x2):
        return torch.cat([x1, x2], dim=self.dim)

class Net(torch.nn.Module):

    def __init__(self, n_input, n_output, n_layer, n_nodes):
        super(Net, self).__init__()


        self.n_layer = n_layer
        self.concat = ConcatenateLayer(dim=1)
        self.Input = torch.nn.Linear(n_input, n_nodes)
        torch.nn.init.xavier_uniform_(self.Input.weight)
        torch.nn.init.normal_(self.Input.bias)

        self.Output = torch.nn.Linear(n_nodes, n_output)
        torch.nn.init.xavier_uniform_(self.Output.weight)
        torch.nn.init.normal_(self.Output.bias)

        self.Hidden = torch.nn.ModuleList()
        for i in range(n_layer):
            self.Hidden.append(torch.nn.Linear(n_nodes, n_nodes))
        for layer in self.Hidden:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.normal_(layer.bias)


    def forward(self, x):
        activation = torch.nn.SiLU()
        y = self.Input(x)
        for layer in self.Hidden:
            y = activation(layer(y))
        y = self.Output(y)
        return y


def trasferLearning(Net1,parameters,device):
    loadPath=parameters["loadPath"]
    if  loadPath is not None:
        Net1.load_state_dict(torch.load(loadPath, map_location=device,weights_only=True))

def Quadrature(quad_type, npg):

    if quad_type == "Gauss":
        if npg == 1:
            pt = np.array([0.0])
            wt = np.array([2.0])

        elif npg == 2:
            pt = np.array([ 1/np.sqrt(3), -1/np.sqrt(3)])
            wt = np.array([ 1.0, 1.0])

        elif npg == 3:
            pt = np.array([ np.sqrt(3/5), -np.sqrt(3/5), 0.0])
            wt = np.array([ 5/9, 5/9, 8/9])

        elif npg == 4:
            pt = np.array([
                 np.sqrt(3/7 + 2/7 * np.sqrt(6/5)),
                -np.sqrt(3/7 + 2/7 * np.sqrt(6/5)),
                 np.sqrt(3/7 - 2/7 * np.sqrt(6/5)),
                -np.sqrt(3/7 - 2/7 * np.sqrt(6/5))
            ])
            wt = np.array([
                (18 - np.sqrt(30)) / 36,
                (18 - np.sqrt(30)) / 36,
                (18 + np.sqrt(30)) / 36,
                (18 + np.sqrt(30)) / 36
            ])

        elif npg == 5:
            pt = np.array([ 0.906179845938664, -0.906179845938664, 0.538469310105683, -0.538469310105683, 0.0])
            wt = np.array([ 0.236926885056189,  0.236926885056189, 0.478628670499366,  0.478628670499366, 0.568888888888889])

        elif npg == 6:
            pt = np.array([ 0.932469514203152, -0.932469514203152, 0.661209386466265, -0.661209386466265, 0.238619186003152, -0.238619186003152])
            wt = np.array([ 0.171324492379170,  0.171324492379170, 0.360761573048139,  0.360761573048139, 0.467913934572691,  0.467913934572691])

        elif npg == 7:
            pt = np.array([ 0.949107912342759, -0.949107912342759, 0.741531185599394, -0.741531185599394, 0.405845151377397, -0.405845151377397, 0.0])
            wt = np.array([ 0.129484966168870,  0.129484966168870, 0.279705391489277,  0.279705391489277, 0.381830050505119,  0.381830050505119, 0.417959183673469])

        elif npg == 8:
            pt = np.array([ 0.960289856497536, -0.960289856497536, 0.796666477413627, -0.796666477413627, 0.525532409916329, -0.525532409916329, 0.183434642495650, -0.183434642495650])
            wt = np.array([ 0.101228536290376,  0.101228536290376, 0.222381034453374,  0.222381034453374, 0.313706645877887,  0.313706645877887, 0.362683783378362,  0.362683783378362])

        elif npg == 9:
            pt = np.array([-0.968160239507626, -0.836031107326636, -0.613371432700590, -0.324253423403809, 0.0, 0.324253423403809, 0.613371432700590, 0.836031107326636, 0.968160239507626])
            wt = np.array([ 0.081274388361574,  0.180648160694857,  0.260610696402935,  0.312347077040003, 0.330239355001260, 0.312347077040003, 0.260610696402935, 0.180648160694857, 0.081274388361574])

        elif npg == 10:
            pt = np.array([-0.973906528517172, -0.865063366688985, -0.679409568299024, -0.433395394129247, -0.148874338981631,  0.148874338981631,  0.433395394129247,  0.679409568299024,  0.865063366688985,  0.973906528517172])
            wt = np.array([ 0.066671344308688,  0.149451349150581,  0.219086362515982,  0.269266719309996,  0.295524224714753,  0.295524224714753,  0.269266719309996,  0.219086362515982,  0.149451349150581,  0.066671344308688])

        elif npg == 12:
            pt = np.array([-0.981560634246719, -0.904117256370475, -0.769902674194305, -0.587317954286617, -0.367831498998180, -0.125233408511469, 0.125233408511469, 0.367831498998180, 0.587317954286617, 0.769902674194305, 0.904117256370475, 0.981560634246719])
            wt = np.array([ 0.047175336386512,  0.106939325995318,  0.160078328543346,  0.203167426723066,  0.233492536538355,  0.249147045813403, 0.249147045813403, 0.233492536538355, 0.203167426723066, 0.160078328543346, 0.106939325995318, 0.047175336386512])

        else:
            raise ValueError(f"Number of points npg={npg} not supported for Gauss")

    elif quad_type == "GaussLobatto":
        if npg == 3:
            wt = np.array([1/3, 4/3, 1/3])
            pt = np.array([-1.0, 0.0, 1.0])

        elif npg == 5:
            wt = np.array([1/10, 49/90, 32/45, 49/90, 1/10])
            pt = np.array([-1.0, -np.sqrt(3/7), 0.0, np.sqrt(3/7), 1.0])

        elif npg == 7:
            wt = np.array([1/21, (124 - 7*np.sqrt(15))/350, (124 + 7*np.sqrt(15))/350, 256/525, (124 + 7*np.sqrt(15))/350, (124 - 7*np.sqrt(15))/350, 1/21])
            pt = np.array([-1.0, -np.sqrt(5/11 + 2/11*np.sqrt(5/3)), -np.sqrt(5/11 - 2/11*np.sqrt(5/3)), 0.0, np.sqrt(5/11 - 2/11*np.sqrt(5/3)), np.sqrt(5/11 + 2/11*np.sqrt(5/3)), 1.0])

        else:
            raise ValueError(f"Number of points npg={npg} not supported for GaussLobatto")

    else:
        raise ValueError(f"Quadrature type '{quad_type}' not recognized")

    return wt, pt


def StressGeo(C1, ty, n, dist):
    # Yield function
    fy = lambda s1,s2,s3,ty: np.sqrt(ty*(-s1*s2+s1**2+s2**2+s3**2*3.0))/(-s1*s2+s1**2+s2**2+s3**2*3.0)
    n=int(n)
    p = 5
    n0 = int(np.ceil(n*0.01))
    n1 = int(n - 6*n0)

    from scipy.stats import qmc
    sampler = qmc.LatinHypercube(d=p)
    X = 2*sampler.random(n=n1) - 1

    # Constant stress states
    X1 = np.zeros((n0,5))
    X1[:,0] = 1
    X2 = np.zeros((n0,5))
    X2[:,1] = 1
    X3 = np.zeros((n0,5))
    X3[:,2] = 1
    Xc = np.vstack([X1,X2,X3])

    # Latin hypercube space plus the constant states
    X = np.vstack([X,Xc,-Xc])

    # Geometry generation
    generate = 0
    ab=[]
    Elm=[]
    n=X.shape[0]
    while(generate<int(n)):
        genera = n-generate
        ab_i, Elm_i = Geometries_set(genera,  dist,C1)
        if len(ab_i)==0:
            continue
        else:
            ab.append(ab_i)
            Elm.extend(Elm_i)
            generate += ab_i.shape[0]

    # Project onto the yield surface
    ab = np.vstack(ab)
    r = np.ones(int(n))*np.inf
    for i in range(n):
        for g in range(len(Elm[i]["PG"])):
            sig = Elm[i]["PG"][g]["Ns"] @ X[i, :]
            val= fy(sig[0], sig[1], sig[2], ty)
            if val < r[i]:
                r[i] = val

    # Scale inside and outside the domain
    sy = X*r.reshape(-1,1)
    ne  = int(0.20*n)   # elastic
    nt  = int(0.40*n)   # transition
    npm = int(0.20*n)   # moderate plastic
    npd = n - ne - nt - npm  # deep plastic

    de  = np.random.uniform(0.0, 0.95, (ne,1))
    dt  = np.random.uniform(0.95, 1.10, (nt,1))
    dpm = np.random.uniform(1.00, 10.0, (npm,1))
    dpd = np.random.uniform(10.0, 30.0, (npd,1))

    d = np.vstack((de, dt, dpm, dpd))
    np.random.shuffle(d)
    s = sy * d

    print(f"Latin hypercube samples: {n1:d}",
    f" Constant samples: {Xc.shape[0]*2:d}",
    f" Total: {X.shape[0]:d}",
    f" Valid configs: {len(ab):d}")

    Xd=np.hstack((ab,s))

    return Xd,Elm


def Geometries_set(n,dist,C1):

    a_training = []
    b_training = []

    for kk in range(int(n)):

        X0 = np.array([
            [-1, -1],
            [ 1, -1],
            [ 1,  1],
            [-1,  1]
        ])

        M = np.array([
            [-1,  1,  1, -1],
            [ 1, -1,  1, -1],
            [-1, -1,  1,  1]
        ])

        rnd_int = lambda  m, M: np.random.rand() * (M - m) + m

        Lx = rnd_int(1,5)
        Ly = rnd_int(1,5)

        Lc = np.sqrt(Lx * Ly)

        a2 = Lx * rnd_int(-0.6, 0.6)
        b2 = Ly * rnd_int(-0.6, 0.6)

        a3 = Lx * rnd_int(-0.6, 0.6)
        b1 = Ly * rnd_int(-0.6, 0.6)

        if dist:
            a = np.array([Lx, a2, a3]) / Lc
            b = np.array([b1, b2, Ly]) / Lc
        else:
            a = np.array([1, 0, 0])
            b = np.array([0, 0, 1])

        X = np.zeros((4, 2))
        detJ = np.zeros(4)

        for i in range(4):

            xi = X0[i, 0]
            eta = X0[i, 1]

            X[i, 0] = a[0]*xi + a[2]*eta + a[1]*xi*eta
            X[i, 1] = b[0]*xi + b[2]*eta + b[1]*xi*eta

            detJ[i] = (a[0] + a[1]*eta)*(b[2] + b[1]*xi) - \
                      (a[2] + a[1]*xi)*(b[0] + b[1]*eta)

        # Keep only configurations with positive Jacobian at every node
        if np.all(detJ > 0):

            a_training.append(a)
            b_training.append(b)

    a_training = np.array(a_training)
    b_training = np.array(b_training)

    outs = np.hstack((a_training, b_training))

    Elm = []

    for ne in range(len(outs)):

        a = a_training[ne]
        b = b_training[ne]

        npg = 2
        typeq = "Gauss"

        wxi, Xi = Quadrature(typeq, npg)
        wet, Eta = Quadrature(typeq, npg)

        He = np.zeros((5, 5))
        PG = []

        g = 0

        for j in range(len(Eta)):
            for i in range(len(Xi)):

                g += 1

                xi = Xi[i].item()
                eta = Eta[j].item()

                r = a[0]*xi + a[2]*eta + a[1]*xi*eta
                t = b[0]*xi + b[2]*eta + b[1]*xi*eta

                Ns = np.array([[1, 0, 0, t, 0],
                               [0, 1, 0, 0, r],
                               [0, 0, 1, 0, 0]])

                wg = wxi[i] * wet[j]

                He += Ns.T @ C1 @ Ns * wg

                PG.append({
                    "xi": xi,
                    "eta": eta,
                    "Ns": Ns
                })

        Elm.append({
            "PG": PG,
            "He": He
        })

    return outs, Elm

def TrainPoint(n_geo):
    ty = 1
    E = 1
    nu = 0.3
    d = 1-nu**2
    C = np.array([[E/d, nu*E/d,   0],
           [nu*E/d, E/d, 0],
            [0,0, E/(2*(1+nu))]])

    C1 = inv(C)

    # Fraction of distorted geometries
    PercDistorti=0.7
    NDist=PercDistorti*n_geo
    NNotDist=(1-PercDistorti)*n_geo
    Xd,Elm = StressGeo(C1,ty,NNotDist,False)
    XdD,ElmD = StressGeo(C1,ty,NDist,True)

    Xd=np.vstack((Xd,XdD))
    Elm.extend(ElmD)
    return Xd,Elm


def loadDataPy(ndmax,device):
    Xdata, Elm = TrainPoint(ndmax)
    Pg = Elm[0]["PG"]
    Ngauss = len(Pg)
    ndmax = len(Xdata)
    Ns_tensor = torch.stack([
        torch.stack([torch.from_numpy(Elm[e]["PG"][g]["Ns"]).double()
                 for g in range(Ngauss)], dim=0)
        for e in range(ndmax)
    ], dim=0).requires_grad_(False).to(device)

    He_tensor = torch.stack([
        torch.from_numpy(Elm[j]["He"]).double()
        for j in range(ndmax)
    ], dim=0).requires_grad_(False).to(device)

    X_tensor = torch.tensor(Xdata, dtype=torch.float64)
    inp = X_tensor.shape[1]
    print(f'Input {len(Xdata):d}')
    print("--")

    return X_tensor, Ns_tensor, He_tensor, inp



def CreateDataSet(X_tensor,device):
    n_total = len(X_tensor)
    dataset = IndexedTensorDataset(X_tensor)

    if device.type=="cuda":
        train_loader = DataLoader(
            dataset,
            batch_size=2048,
            shuffle=True,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            dataset,
            batch_size=256,
            shuffle=True,
        )
    print(f"Total samples: {n_total}")

    return train_loader


# Training functions
def FunzioneSnervamento_vec(M, sig, tauy):
    # sig: (..., 3)
    J2 = 0.5 * torch.einsum('...i,ij,...j->...', sig, M, sig)
    f = (torch.sqrt(J2.clamp(min=1e-6)) - tauy) / tauy
    return f

def loss_HK_vecAugmented(M, Ns, He, fy, Beta, Beta0, lam_i, mu):
    diff = Beta -Beta0[:, 6:11]
    l1 = 0.5 * torch.einsum('bi,bij,bj->b', diff, He, diff)
    sig = torch.einsum('bnij,bj->bni', Ns, Beta)
    fs= FunzioneSnervamento_vec(M, sig, fy)
    c=relu(fs)
    # Augmented-Lagrangian penalty: linear (multiplier) + quadratic term
    ci=((c*lam_i).sum(dim=1)+mu*0.5*(c**2).sum(dim=1))
    penalties = ci.mean()+l1.mean()
    return penalties,c



def trainAdamAL(Net1,train_loader,Ns,He,parametri,dim,device):
    print("-------------------------------")
    M=parametri["M"].to(device)
    fy=parametri["fy"]
    nepoch=parametri["nepoch"]
    lrate=1e-3
    optimizer = torch.optim.Adam(list(Net1.parameters()), lr=lrate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=250
    )

    controlPoint= Ns.shape[1]   
    lam=torch.ones((dim,controlPoint),dtype=torch.float64,device=device)
    mu=1.0

    training_loss=[]
    training_viol=[]

    for epoch in range(nepoch):
        Net1.train()
        epoch_loss = 0.0
        max_violation_epoch = 0.0

        for X_batch,ind_batch in train_loader:
            ind_batch = ind_batch.view(-1).long()
            Ns_batch = Ns[ind_batch, :, :, :]
            He_batch = He[ind_batch, :, :]
            if device.type=="cuda":
                X_batch = X_batch.to(device, non_blocking=True)

            Ypred = Net1(X_batch)
            loss,c=loss_HK_vecAugmented(M, Ns_batch, He_batch, fy, Ypred, X_batch, lam[ind_batch,:], mu)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(Net1.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                epoch_loss += loss.item()
                # Augmented-Lagrangian multiplier update
                lam[ind_batch,:] += mu *c.detach()
                lam[ind_batch,:] = torch.clamp(lam[ind_batch, :], 0, 100)
                max_violation_epoch += c.mean().item()

        training_loss.append(epoch_loss/len(train_loader))
        training_viol.append(max_violation_epoch/len(train_loader))

        if epoch>200:
          scheduler.step(epoch_loss/len(train_loader))

        with torch.no_grad():
            print(  f"Epoch:{epoch} "
                    f"LR:{optimizer.param_groups[0]['lr']:.2e} ",
                    f"epoch_loss:{epoch_loss/len(train_loader):.6e}, "
                    f"v:{max_violation_epoch/len(train_loader):.2e}")
            if epoch % 30 == 0:
              torch.save(Net1.state_dict(), parametri["SavePath"]+".pth")

              if optimizer.param_groups[0]['lr']<1e-7:
                print("Stopping: learning rate below threshold.")
                break

    torch.save(Net1.state_dict(), parametri["SavePath"]+"lastModel.pth")
    print(f'Network saved in:{parametri["SavePath"]}')
    return


if __name__ == "__main__":
    device=choicedevice()
    ndmax =50000   # Number of samples to generate
    E = 1
    nu = 0.3
    nepoch = 10000

    d = 1-nu**2
    C = torch.from_numpy(np.array([
        [E/d, nu*E/d, 0],
        [nu*E/d, E/d, 0],
        [0, 0, E/(2*(1+nu))]
    ])).to(device).double()

    fy = 1.0
    M = torch.from_numpy(2 * np.array([
            [1,   -0.5,  0],
            [-0.5, 1,    0],
            [0,    0,    3]
        ])).requires_grad_(False).double()
    
    #LoadPath, to do trasfer learning, set the path to the pre-trained model. If None, training starts from scratch.
    #SavePath, path to save the trained model.
    
    parametri={"E":E,
                "nu":nu,
                "d":d,
                "C":C,
                "fy":fy,
                "M":M,
                "nepoch":nepoch,
                "loadPath":None,
                "SavePath":"Net5b_GL5"}
    relu=torch.nn.ReLU()

    start = time.time()
    Net1 = Net(11, 5, 10, 64).to(device).double()

    X_tensor,Ns_tensor,He_tensor,inp=loadDataPy(ndmax,device)
    train_loader=CreateDataSet(X_tensor,device)
    training = trainAdamAL(Net1,train_loader,Ns_tensor,He_tensor,parametri,Ns_tensor.shape[0],device)

    end=time.time()
    print("Time:", end - start, "seconds")

    print("end")
