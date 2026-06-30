"""
Physics-Informed Neural Network for element-level elastoplastic integration
Author: Fedele Morrone, Francesco Salvatore Liguori
Date: 30/06/2026
--------------------------------------------------------------------------
"""

import numpy as np
import torch
device = torch.device("cpu")
if device=='cuda':
    torch.backends.cudnn.enabled = True
from torch.func import jacrev, vmap

print("Device:", device)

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
        self.activation = torch.nn.SiLU()  

        self.concat = ConcatenateLayer(dim=1)  # layer di unione
        self.Input = torch.nn.Linear(n_input, n_nodes)   # linear layer
        torch.nn.init.xavier_uniform_(self.Input.weight) # wigths and bias initiation
        torch.nn.init.normal_(self.Input.bias)

        self.Output = torch.nn.Linear(n_nodes, n_output)
        torch.nn.init.xavier_uniform_(self.Output.weight)
        torch.nn.init.normal_(self.Output.bias)

        self.Hidden = torch.nn.ModuleList() # hidden layer list
        for i in range(n_layer):
            self.Hidden.append(torch.nn.Linear(n_nodes, n_nodes))
        for layer in self.Hidden:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.normal_(layer.bias)

    def forward(self, x):
        y = self.Input(x) 
        for layer in self.Hidden:
            y = self.activation(layer(y))
        y = self.Output(y)
        return y

    
def load_models(Model,npg=2):
    global Net1
    print(npg);
    if Model=="GaussLobatto":
        print("Gauss-Lobatto 5x5 Net ------")
        Net1 = Net(11, 5,10, 64).to(device).double() 
        Net1.load_state_dict(torch.load(r"Net5b_GL_db.pth", map_location=device, weights_only=True))      
    else:
        print("Gauss 2x2 Net  ------")
        # - - - Uncomment the desired case to load the corresponding model
        # CASE 1: Net PINN-HE-6
        # Net1 = Net(11, 5, 6, 64).to(device).double() 
        # Net1.load_state_dict(torch.load(r"Net_PINN-HE-6.pth", map_location=device))
        # CASE 2: Net PINN-HE-10
        Net1 = Net(11, 5, 10, 64).to(device).double() 
        Net1.load_state_dict(torch.load(r"Net_PINN-HE-10.pth", map_location=device))
        # CASE 3: Net PINN-HE-16
        # Net1 = Net(11, 5, 16, 64).to(device).double() 
        # Net1.load_state_dict(torch.load(r"Net_PINN-HE-16.pth", map_location=device))

def f_single(beta_i, ab_i):
    x = torch.cat([ab_i, beta_i], dim=0).unsqueeze(0)
    out = Net1(x)
    return out.squeeze(0) 

# Inference and autograd
def predict_and_grad(X):
    X_tensor  = torch.tensor(np.array(X),  dtype=torch.float64, device=device)
    if X_tensor.dim() == 1:
        X_tensor  = X_tensor.unsqueeze(0)
    B = X_tensor.shape[0]
    ab   = X_tensor[:, :6].detach()
    beta = X_tensor[:, 6:11].detach().requires_grad_(True)
    X_t  = torch.cat([ab, beta], dim=1)
    S = Net1(X_t)

    J = vmap(jacrev(f_single))(beta, ab)
    J = J.contiguous()
    return (
        S.detach().cpu().numpy(),
        J.detach().cpu().numpy()
    )