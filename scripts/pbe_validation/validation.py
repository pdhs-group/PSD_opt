# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 08:53:21 2025

@author: px2030
"""
import os
import numpy as np
import math
import copy
import time
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from dpbe import DPBESolver, ExtruderPBESolver
from wmcpbe.config import ExplicitPopulation
from wmcpbe.routes import create_solver
from new.validation import (
    CaseConfig, WMCPBEVariantConfig, wmcpbe_validation_settings, build_wmcpbe_recipe,
)
from qmom import PBMSolver
import pbe_core.plotter.plotter as pt
from pbe_core.plotter.KIT_cmap import c_KIT_green, c_KIT_red, c_KIT_blue

MIN = 1e-40

class PBEValidation():
    def __init__(self, dim, grid, NS, S, kernel, process,
                 c=1, x=2e-6, beta0=1e-2, t=None, NC=3, Extruder=False,
                 mom_n_order=2, mom_n_add=10, use_psd=False, dist_path=None):
        ## Required input parameters.
        self.dim = dim
        self.grid = grid
        self.NS = NS
        self.S = S
        self.kernel = kernel
        self.process = process
    
        self.c = c
        self.x = x
        self.beta0 = beta0
        self.t = t
        self.NC = NC
        self.Extruder = Extruder
    
        self.n0 = 3 * c / (4 * math.pi * (x / 2) ** 3)
    
        self.mom_n_order = mom_n_order
        self.mom_order = 2 * mom_n_order
        self.mom_n_add = mom_n_add
    
        self.use_psd = use_psd
        self.dist_path = dist_path
        
        ## Default parameters.
        self.V_unit = 1.0
        self.G = 1
        self.P1 = 1e-2
        self.P2 = 1
        # The number of times to repeat the MC-PBE
        self.N_MC = 40
        self.mom_a0 = 100000
        ## Check if the psd file is available
        if self.use_psd:
            if self.dist_path is None:
                raise ValueError("The full path to initial PSD file must be provided!")
            elif not os.path.exists(self.dist_path):
                raise FileNotFoundError(f"The provided initial PSD file not found at: {self.dist_path}")
            init_psd = np.load(dist_path, allow_pickle=True).item()
            ## The particle distribution created by full_psd follows the volume normal distribution, 
            ## so the resulting number density distribution is usually concentrated on the left side of the coordinate axis.
            ## If the original coordinates are used directly, 
            ## there will be only a large number of small particles at the initial moment, 
            ## which may cause large errors in the calculation of dPBE under breakage case. 
            ## The scaling factor here is equivalent to translating the entire coordinate axis, 
            ## making the peak of the number density distribution closer to the middle position, 
            ## and will not affect the absolute value of the calculation result.
            self.x = init_psd['r0_001'] * 2 * 1e-1
        
    def init_all(self):
        self.init_pbe(self.NS, self.S, self.dim, self.t, self.grid, self.process)
        self.init_mcpbe(self.dim, self.t, self.process)
        self.init_pbm(self.dim, self.t, self.process, self.mom_n_order, self.mom_n_add)
        
    def init_pbe(self, NS, S, dim, t, grid, process):
        if not self.Extruder:
            self.p = DPBESolver(dim=dim, t_vec=t, load_attr=False,f=grid)
        else:
            self.p = ExtruderPBESolver(dim=dim, NC=self.NC, t_vec=t, load_attr=False,disc=grid)
        self.p.NS = NS
        self.p.S = S
        self.p.USE_PSD = self.use_psd
        new_x = getattr(self, 'new_x', None)
        if new_x is None:
            self.p.R01, self.p.R03 = self.x/2, self.x/2
        else:
            self.p.R01, self.p.R03 = new_x/2, new_x/2
        self.p.DIST1, self.p.DIST3 = self.dist_path, self.dist_path
        self.p.alpha_prim = np.ones(dim**2)
        self.p.G = self.G
        self.p.V_unit = self.V_unit
        self.p.process_type = process
        self.p.core.calc_R()
        self.p.core.init_N(reset_N=True, N01=self.n0, N03=self.n0)
        
        if dim == 1:
            self.v0 = self.p.V[1]
        elif dim == 2:
            self.v0 = (self.p.V1[1] + self.p.V3[1]) /2
    
    def init_mcpbe(self, dim, t, process):
        N = self.p.N / self.p.V_unit
        mc_n0 = np.sum(N[..., 0])
        self.Vc = self.mom_a0 / mc_n0
        a_array = np.round(N[..., 0] * self.Vc).astype(int)
        self.V_flat = np.zeros((dim+1, np.sum(a_array)))
        
        cnt = 0
        if dim == 1:
            for i in range(1, len(self.p.V)):
                self.V_flat[0, cnt:cnt + a_array[i]] = np.full(a_array[i], self.p.V[i]) 
                cnt += a_array[i]
        elif dim == 2:
            for i in range(self.p.V.shape[0]):
                for j in range(self.p.V.shape[1]):
                    if a_array[i, j] > 0:
                        self.V_flat[0, cnt:cnt + a_array[i, j]] = np.full(a_array[i, j], self.p.V[i, 0])
                        self.V_flat[1, cnt:cnt + a_array[i, j]] = np.full(a_array[i, j], self.p.V[0, j])
                        cnt += a_array[i, j]
        self.V_flat[-1, :] = np.sum(self.V_flat[:dim, :], axis=0)
            
    def init_pbm(self, dim, t, process, mom_n_order, mom_n_add):
        self.p_mom = PBMSolver(dim, t_vec=t, load_attr=False)
        self.p_mom.n_order = mom_n_order                          # Number of the simple nodes [-]
        self.p_mom.n_add = mom_n_add                          # Number of additional nodes [-] 
        self.p_mom.GQMOM = False
        self.p_mom.GQMOM_method = "gaussian"
        self.p_mom.USE_PSD = self.use_psd
        self.p_mom.process_type = process
        self.p_mom.G = self.G
        self.p_mom.alpha_prim = np.ones(dim**2)
        self.p_mom.V_unit = self.V_unit
        self.p_mom.DIST1 = self.dist_path
        self.p_mom.DIST3 = self.dist_path
        if dim == 1:
            self.p_mom.x_max = 1
            self.p_mom.moments = np.zeros((self.p_mom.n_order*2,self.p_mom.t_num))
            self.p_mom.moments[:,0] = np.array([np.sum(self.p.V**k*self.p.N[:,0]) for k in range(2*self.p_mom.n_order)])
            self.p_mom.normalize_mom()
        elif dim == 2:
            self.p.N[0,0,:] = 0.0
            self.p_mom.moment_2d_indices_c()
            mu_num = len(self.p_mom.indices)
            self.p_mom.moments = np.zeros((mu_num, self.p_mom.t_num))
            for idx in range(mu_num):
                k = self.p_mom.indices[idx][0]
                l = self.p_mom.indices[idx][1]
                self.p_mom.moments[idx,0] = np.sum((self.p.X1_vol*self.p.V)**k
                                                   *(self.p.X3_vol*self.p.V)**l
                                                   *self.p.N[:,:,0]) * self.p_mom.V_unit
            
        self.p_mom.set_tol(self.p_mom.moments[:,0])
            
    
    def init_mu(self):
        if self.p.t_vec is None:
            if self.kernel == "const":
                self.p.t_vec = np.arange(0, 5, 0.25, dtype=float)
            elif self.kernel == "sum":
                self.p.t_vec = np.arange(0, 100, 10, dtype=float)
        t = self.p.t_vec
        
        self.mu_as = np.ones((3,3,len(t)))
        self.mu_pbe = np.zeros((3,3,len(t)))
        self.mu_mc = np.zeros((3,3,len(t)))  
        self.mu_pbm = np.zeros((3,3,len(t)))  
        ## std_mu_mc is used for Monte-Carlo-PBESolver
        self.std_mu_mc = np.zeros((3,3,len(t)))
    
    def set_kernel_params(self, solver):
        if self.kernel == "const":
            solver.COLEVAL = 3                          
            solver.SIZEEVAL = 1
            solver.CORR_BETA = self.beta0
            solver.BREAKRVAL = 1
            solver.BREAKFVAL = 2
            solver.pl_P1 = self.P1
            solver.pl_P2 = self.P2
            solver.pl_P3 = self.P1
            solver.pl_P4 = self.P2
            
        elif self.kernel == "sum":
            solver.COLEVAL = 4                          
            solver.SIZEEVAL = 1
            solver.CORR_BETA = self.beta0 / self.v0
            solver.BREAKRVAL = 2
            solver.BREAKFVAL = 2
            solver.pl_P1 = self.P1
            solver.pl_P2 = self.P2
            solver.pl_P3 = self.P1
            solver.pl_P4 = self.P2
            
    def calculate_pbe(self):
        self.p.core.calc_F_M()
        self.p.core.calc_B_R()
        self.p.core.calc_int_B_F()
        self.p.core.solve_PBE()
        self.mu_pbe = self.p.post.calc_mom_t()
        
    def calculate_mc_pbe(self):
        mu_tmp = []
        case = CaseConfig(
            dim=self.dim, kernel=self.kernel, process=self.process, t_vec=self.p.t_vec,
            beta0=self.beta0, p1=self.P1, p2=self.P2, g=self.G,
        )
        variant = WMCPBEVariantConfig(
            name="wmcpbe", repeats=self.N_MC, base_seed=42, maxiter=100_000_000,
            attrs={"a0": self.mom_a0, "agg_dW_const": 20.0, "break_dW_const": 50.0},
        )
        settings = wmcpbe_validation_settings(case, variant.attrs, reference_volume=self.v0)
        initial = ExplicitPopulation(
            self.V_flat[:self.dim], np.ones(self.V_flat.shape[1]), self.Vc,
            compression_count=1000, compression_basis="Q3",
        )
        self.p_mc = create_solver(build_wmcpbe_recipe(case, variant, initial, settings))
        results, _ = self.p_mc.solve_repeats(N=self.N_MC, base_seed=42)
        for i in range(self.N_MC):
            mu_tmp.append(results[i]['moments'])
        self.mu_mc = np.mean(mu_tmp, axis=0)
        if self.N_MC > 1: 
            self.std_mu_mc = np.std(mu_tmp,ddof=1,axis=0)
    
    def calculate_pbm(self):
        self.p_mom.core.solve_PBM()
        if self.p_mom.dim == 1:
            self.mu_pbm[:,0,:] = self.p_mom.moments[:3,:]
        elif self.p_mom.dim == 2:
            for idx, (i, j) in enumerate(self.p_mom.indices):
                if i < 3 and j < 3: 
                    self.mu_pbm[i, j, :] = self.p_mom.moments[idx, :]
            
    def calculate_as_pbe(self, t=None):
        t = self.p.t_vec if t is None else t
        
        if self.kernel == "const":
            if self.p.dim == 1:
                # self.v0 = self.p.V[1]
                if self.p.process_type == "agglomeration":
                    self.mu_as[0,0,:] = 2*self.mu_pbe[0,0,0]/(2+self.beta0*self.mu_pbe[0,0,0]*t)
                    self.mu_as[1,0,:] = np.ones(t.shape)*self.c 
                    self.mu_as[2,0,:] = float(self.mu_pbe[2,0,0]) + self.beta0 * (self.mu_pbe[1,0,0]**2) * t
                elif self.p.process_type == "breakage":
                    for k in range(3):
                        self.mu_as[k, 0, :] = self.mu_pbe[k, 0, 0] * np.exp(self.P1 * (2.0 / (k + 1) - 1.0) * t)
                elif self.p.process_type == "mix":
                    K = float(self.beta0)
                    b0 = float(self.P1)
                    mu00_0 = float(self.mu_pbe[0,0,0])   # number
                    mu10_0 = float(self.mu_pbe[1,0,0])   # mass/volume (conserved)
                    mu20_0 = float(self.mu_pbe[2,0,0])   # 2nd moment
                    self.mu_as[1, 0, :] = mu10_0
                
                    # mu00: dmu00/dt = b0*mu00 - (K/2)*mu00^2  (logistic)
                    if abs(b0) < 1e-30:
                        # pure agglomeration limit
                        self.mu_as[0, 0, :] = mu00_0 / (1.0 + 0.5 * K * mu00_0 * t)
                    else:
                        e = np.exp(b0 * t)
                        self.mu_as[0, 0, :] = (mu00_0 * e) / (1.0 + (0.5 * K * mu00_0 / b0) * (e - 1.0))
                
                    # mu20: dmu20/dt = K*mu10^2 + b0*(2/(2+1)-1)*mu20 = K*mu10^2 - (b0/3)*mu20
                    if abs(b0) < 1e-30:
                        self.mu_as[2, 0, :] = mu20_0 + K * (mu10_0 ** 2) * t
                    else:
                        decay = np.exp(-(b0 / 3.0) * t)
                        self.mu_as[2, 0, :] = mu20_0 * decay + (3.0 * K * (mu10_0 ** 2) / b0) * (1.0 - decay)
                else:
                    print("not yet coded")
            elif self.p.dim == 2:
                # v10 = self.p.V1[1]
                # v30 = self.p.V3[1]
                if self.p.process_type == "agglomeration":
                    # n0_tot = 2*self.n0
                    # self.mu_as[0,0,:] = 2*n0_tot/(2+self.beta0*n0_tot*t)
                    # self.mu_as[1,0,:] = np.ones(t.shape)*self.c         
                    # self.mu_as[0,1,:] = np.ones(t.shape)*self.c
                    # self.mu_as[1,1,:] = self.c**2*self.beta0*n0_tot*t/n0_tot
                    # self.mu_as[2,0,:] = self.c*(v10+self.c*self.beta0*n0_tot*t/n0_tot) 
                    # self.mu_as[0,2,:] = self.c*(v30+self.c*self.beta0*n0_tot*t/n0_tot) 
                    K = float(self.beta0)
                    mu00_0 = float(self.mu_pbe[0,0,0])
                    mu10_0 = float(self.mu_pbe[1,0,0])
                    mu01_0 = float(self.mu_pbe[0,1,0])
                    mu11_0 = float(self.mu_pbe[1,1,0])
                    mu20_0 = float(self.mu_pbe[2,0,0])
                    mu02_0 = float(self.mu_pbe[0,2,0])
                    self.mu_as[0,0,:] = mu00_0 / (1.0 + 0.5 * K * mu00_0 * t)
                    self.mu_as[1,0,:] = mu10_0
                    self.mu_as[0,1,:] = mu01_0
                    self.mu_as[1,1,:] = mu11_0 + K * mu10_0 * mu01_0 * t
                    self.mu_as[2,0,:] = mu20_0 + K * (mu10_0 ** 2) * t
                    self.mu_as[0,2,:] = mu02_0 + K * (mu01_0 ** 2) * t
                    
                elif self.p.process_type == "breakage":
                    for k in range(3):
                        for l in range(3):
                            self.mu_as[k,l,:] = self.mu_pbe[k,l,0]*np.exp(self.P1*(2/((k+1)*(l+1))-1)*t)
                elif self.p.process_type == "mix":
                    # ---- 2D: const agglomeration (K) + const breakage (b0), up to 2nd order ----
                    K = float(self.beta0)
                    b0 = float(self.P1)
                
                    mu00_0 = float(self.mu_pbe[0, 0, 0])
                    mu10_0 = float(self.mu_pbe[1, 0, 0])
                    mu01_0 = float(self.mu_pbe[0, 1, 0])
                    mu11_0 = float(self.mu_pbe[1, 1, 0])
                    mu20_0 = float(self.mu_pbe[2, 0, 0])
                    mu02_0 = float(self.mu_pbe[0, 2, 0])
                
                    # 1st moments conserved
                    self.mu_as[1, 0, :] = mu10_0
                    self.mu_as[0, 1, :] = mu01_0
                
                    # mu00: dmu00/dt = b0*mu00 - (K/2)*mu00^2
                    if abs(b0) < 1e-30:
                        self.mu_as[0, 0, :] = mu00_0 / (1.0 + 0.5 * K * mu00_0 * t)
                    else:
                        e = np.exp(b0 * t)
                        self.mu_as[0, 0, :] = (mu00_0 * e) / (1.0 + (0.5 * K * mu00_0 / b0) * (e - 1.0))
                
                    # mu11: dmu11/dt = K*mu10*mu01 + b0*(2/((2)(2)) - 1)*mu11 = K*mu10*mu01 - (b0/2)*mu11
                    if abs(b0) < 1e-30:
                        self.mu_as[1, 1, :] = mu11_0 + K * mu10_0 * mu01_0 * t
                    else:
                        decay = np.exp(-(b0 / 2.0) * t)
                        self.mu_as[1, 1, :] = mu11_0 * decay + (2.0 * K * mu10_0 * mu01_0 / b0) * (1.0 - decay)
                
                    # mu20, mu02: dmu20/dt = K*mu10^2 - (b0/3)*mu20 ; dmu02/dt = K*mu01^2 - (b0/3)*mu02
                    if abs(b0) < 1e-30:
                        self.mu_as[2, 0, :] = mu20_0 + K * (mu10_0 ** 2) * t
                        self.mu_as[0, 2, :] = mu02_0 + K * (mu01_0 ** 2) * t
                    else:
                        decay = np.exp(-(b0 / 3.0) * t)
                        self.mu_as[2, 0, :] = mu20_0 * decay + (3.0 * K * (mu10_0 ** 2) / b0) * (1.0 - decay)
                        self.mu_as[0, 2, :] = mu02_0 * decay + (3.0 * K * (mu01_0 ** 2) / b0) * (1.0 - decay)
                else:
                    print("Analytical solution for breakage case in 1-d not yet coded!")
                    
        elif self.kernel == "sum":        
            if self.p.dim == 1:
                if self.p.process_type == "agglomeration":
                    ### ANALYTICAL SOLUTION FROM KUMAR DISSERTATION A.11
                    self.mu_as[0,0,:] = self.n0*np.exp(-self.beta0*self.n0*t) # without self.v0, therfore p.CORR_BETA also divided by self.v0
                    self.mu_as[1,0,:] = np.ones(t.shape)*self.c
                    phi = 1-np.exp(-self.beta0*self.n0*t)
                    self.mu_as[2,0,:] = self.c*(self.v0+self.c*(2-phi)*phi/(self.n0*(1-phi)**2)) 
                elif self.p.process_type == "breakage":
                    if self.p.disc == 'uni':
                        V = self.p.V
                    else:
                        V = self.p.V_e
                    # see Kumar Dissertation A.1
                    NS = self.p.NS
                    N_as = np.zeros((NS,len(t)))
                    V_sum = np.zeros((NS,len(t)))
                    for i in range(NS):
                        for j in range(len(t)):
                            if i != NS-1:
                                N_as[i,j] = (-(t[j]*self.p.V[-1]+1)+t[j]*V[i+1])*np.exp(-V[i+1]*t[j])-\
                                    (-(t[j]*self.p.V[-1]+1)+t[j]*V[i])*np.exp(-V[i]*t[j])
                            else:
                                N_as[i,j] = (-(t[j]*self.p.V[-1]+1)+t[j]*self.p.V[i])*np.exp(-self.p.V[i]*t[j])-\
                                    (-(t[j]*self.p.V[-1]+1)+t[j]*V[i])*np.exp(-V[i]*t[j]) + \
                                    (np.exp(-t[j]*self.p.V[i]))
                            V_sum[i,j] = N_as[i,j] * self.p.V[i]
                    self.mu_as[0,0,:] = N_as.sum(axis=0)
                    self.mu_as[1,0,:] = np.ones(t.shape)*self.c 
                else:
                    self.mu_as[0,0,:] = np.ones(t.shape)*self.c 
                    self.mu_as[1,0,:] = np.ones(t.shape)*self.c 
            elif self.p.dim == 2:
                if self.p.process_type == "agglomeration":
                    ### ANALYTICAL SOLUTION FROM KUMAR DISSERTATION A.11
                    n0_tot = 2*self.n0
                    self.mu_as[0,0,:] = n0_tot*np.exp(-self.beta0*n0_tot*t) # without self.v0, therfore p.CORR_BETA also divided by self.v0
                    self.mu_as[1,0,:] = np.ones(t.shape)*self.c
                    self.mu_as[0,1,:] = np.ones(t.shape)*self.c
                    phi = 1-np.exp(-self.beta0*n0_tot*t)        
                    self.mu_as[1,1,:] = self.c**2*(2-phi)*phi/(n0_tot*(1-phi)**2)
                    self.mu_as[2,0,:] = self.c*(self.v0+self.c*(2-phi)*phi/(n0_tot*(1-phi)**2)) 
                elif self.p.process_type == "breakage":
                    ### See Leong-Table 1.
                    self.mu_as[0,1,:] =self. p.V1[-1]
                    self.mu_as[1,0,:] = self.p.V3[-1]
                    self.mu_as[0,0,:] = 1 + self.p.V[-1,-1]*t
                    # for k in range(2):
                    #     for l in range(2):
                    #         mu_as[k,l,:] = np.exp((2/((k+1)*(l+1))-1)*t)
                else:
                    for k in range(2):
                        for l in range(2):
                            self.mu_as[k,l,:] = np.ones(t.shape)*self.c
                        
    def calculate_case(self, calc_mc=True, calc_pbm=True):
        self.init_mu()
        
        # if calc_pbe:
        self.set_kernel_params(self.p)
        time_start = time.time()
        self.calculate_pbe()
        time_end = time.time()
        print("dPBE calculate : ", time_end-time_start)
        if calc_mc:
            time_start = time.time()
            self.calculate_mc_pbe()
            time_end = time.time()
            print("MC calculate : ", time_end-time_start)
        if calc_pbm:
            self.set_kernel_params(self.p_mom)
            time_start = time.time()
            self.calculate_pbm()
            time_end = time.time()
            print("QMOM calculate : ", time_end-time_start)
        # if not self.use_psd:
        self.calculate_as_pbe()
              
    def init_plot(self, default = False, size = 'half', extra = False, mrksize = 5):
        
        if size == 'full':
            pt.plot_init(scl_a4=1, page_lnewdth_cm=13.858, figsze=[12.8,4.8*(4/3)],lnewdth=0.8,
                         mrksze=mrksize,use_locale=True, fontsize=9, labelfontsize=9, tickfontsize=8)
            if extra:
                pt.plot_init(scl_a4=1, page_lnewdth_cm=18.486, figsze=[12.8*(18.486/13.858),4.8*(4/3)],lnewdth=0.8,
                         mrksze=mrksize,use_locale=True, fontsize=9, labelfontsize=9, tickfontsize=8)
        if size == 'half':
            pt.plot_init(scl_a4=2, page_lnewdth_cm=13.858, figsze=[6.4,4.8*(4/3)],lnewdth=0.8,
                         mrksze=mrksize,use_locale=True, fontsize=9, labelfontsize=9, tickfontsize=8)
            if extra:
                pt.plot_init(scl_a4=2, page_lnewdth_cm=18.486*2, figsze=[6.4*(18.486/13.858),4.8*(4/3)],lnewdth=0.8,
                         mrksze=mrksize*2,use_locale=True, fontsize=9*2, labelfontsize=9*2, tickfontsize=8*2)
        if default:
                pt.plot_init(scl_a4=2, page_lnewdth_cm=13.858, figsze=[6.4,4.8*(4/3)],lnewdth=0.8,
                         mrksze=mrksize,use_locale=True, fontsize=9, labelfontsize=9, tickfontsize=8)
    
    def plot_all_moments(self, ALPHA=0.7, REL=True):
        self.ax1, self.fig1 = self.plot_moment_t(i=0, j=0, label=None, rel=REL, alpha = ALPHA)
        self.ax2, self.fig2 = self.plot_moment_t(i=1, j=0, label=None, rel=REL, alpha = ALPHA)
        self.ax4, self.fig4 = self.plot_moment_t(i=2, j=0, label=None,labelpos='se', rel=REL, alpha = ALPHA)
        if self.p.dim == 2:
            self.ax3, self.fig3 = self.plot_moment_t(self.mu_as[:,:,1:], self.mu_pbe[:,:,1:], self.mu_mc[:,:,1:], std_mu_mc = self.std_mu_mc[:,:,1:], 
                                      i=1, j=1, t_mod=self.p.t_vec[1:], label=None,labelpos='se', rel=REL, alpha = ALPHA)
            self.ax5, self.fig5 = self.plot_total_volume_t(rel=REL, alpha=ALPHA)
            
    def add_new_moments(self, NS=None, S=None, ALPHA=0.7, REL=True):
        # if self.p.process_type == "breakage":
        #     print(
        #         "Breakage process does not support modifying NS or S in validation. "
        #         "The initial conditions of the breakage process are directly tied to NS and S. "
        #         "Modifying them is equivalent to changing the initial conditions.\n"
        #         "add_new_moments() function will be skipped."
        #     )
        #     return
        NS = self.p.NS if NS is None else NS
        S = self.p.S if S is None else S
        self.init_pbe(NS, S, self.p.dim, self.p.t_vec, self.p.disc, self.p.process_type)
        self.set_kernel_params(self.p)
        self.calculate_pbe()
        self.ax1, self.fig1 = self.add_moment_t(fig=self.fig1, ax=self.ax1, i=0, j=0, rel=REL, alpha = ALPHA)
        self.ax2, self.fig2 = self.add_moment_t(fig=self.fig2, ax=self.ax2, i=1, j=0, rel=REL, alpha = ALPHA)
        self.ax4, self.fig4 = self.add_moment_t(fig=self.fig4, ax=self.ax4, i=2, j=0, rel=REL, alpha = ALPHA)
        if self.p.dim == 2:
            self.ax3, self.fig3 = self.add_moment_t(self.mu_pbe[:,:,1:], self.fig3, self.ax3, i=1, j=1, t_mod=self.p.t_vec[1:], rel=REL, alpha = ALPHA)
            self.ax5, self.fig5 = self.add_total_volume_t(mu=self.mu_pbe, fig=self.fig5, ax=self.ax5, rel=REL, alpha=ALPHA)

    def plot_total_volume_t(self, mu_as=None, mu_pbe=None, mu_mc=None, std_mu_mc=None, mu_pbm=None,
                            t_mod=None, fig=None, ax=None, label=None, labelpos='sw', rel=False, alpha=1):
        if self.p.dim != 2:
            return ax, fig

        if fig is None or ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1)

        mu_as = self.mu_as if mu_as is None else mu_as
        mu_pbe = self.mu_pbe if mu_pbe is None else mu_pbe
        mu_mc = self.mu_mc if mu_mc is None else mu_mc
        std_mu_mc = self.std_mu_mc if std_mu_mc is None else std_mu_mc
        mu_pbm = self.mu_pbm if mu_pbm is None else mu_pbm
        tp = self.p.t_vec if t_mod is None else t_mod

        if rel:
            ylbl = 'Relative Total Particle Volume / $-$'
        else:
            ylbl = 'Total Particle Volume $(\mu_{10} + \mu_{01})$ / $m^3$'

        if mu_as is not None:
            vol_as = mu_as[1, 0, :] + mu_as[0, 1, :]
            if rel:
                vol_as = vol_as / (vol_as[0] + MIN)
            ax, fig = pt.plot_data(tp, vol_as, fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   ylbl=ylbl, alpha=alpha,
                                   lbl='Analytical Solution', clr='k', mrk='o')

        if mu_pbe is not None:
            vol_pbe = mu_pbe[1, 0, :] + mu_pbe[0, 1, :]
            if rel:
                vol_pbe = vol_pbe / (vol_pbe[0] + MIN)
            ax, fig = pt.plot_data(tp, vol_pbe, fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   ylbl=ylbl, lbl='dPBE',
                                   clr=c_KIT_green, mrk='^', alpha=alpha, mrkedgecolor='k')

        if mu_mc is not None:
            vol_mc = mu_mc[1, 0, :] + mu_mc[0, 1, :]
            vol_mc_err = None
            if std_mu_mc is not None:
                vol_mc_err = np.sqrt(std_mu_mc[1, 0, :] ** 2 + std_mu_mc[0, 1, :] ** 2)
            if rel:
                if vol_mc_err is not None:
                    vol_mc_err = vol_mc_err / (vol_mc[0] + MIN)
                vol_mc = vol_mc / (vol_mc[0] + MIN)

            ax, fig = pt.plot_data(tp, vol_mc, err=vol_mc_err, fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   ylbl=ylbl, lbl='MC',
                                   clr=c_KIT_red, mrk='s', alpha=alpha, mrkedgecolor='k')

        if mu_pbm is not None:
            vol_pbm = mu_pbm[1, 0, :] + mu_pbm[0, 1, :]
            if rel:
                vol_pbm = vol_pbm / (vol_pbm[0] + MIN)
            ax, fig = pt.plot_data(tp, vol_pbm, fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   ylbl=ylbl, lbl='QMOM',
                                   clr=c_KIT_blue, mrk='D', alpha=alpha, mrkedgecolor='k')

        if mu_pbe is not None:
            vol_pbe = mu_pbe[1, 0, :] + mu_pbe[0, 1, :]
            if rel:
                vol_pbe = vol_pbe / (vol_pbe[0] + MIN)
            ax.set_ylim([np.min([vol_pbe]) * 0.9, np.max([vol_pbe]) * 1.1])

        if label is not None:
            if labelpos == 'se':
                ax.text(0.98, 0.02, label, transform=ax.transAxes, horizontalalignment='right',
                        verticalalignment='bottom', bbox=dict(alpha=0.8, facecolor='w', edgecolor='none', pad=1.2))
            else:
                ax.text(0.02, 0.02, label, transform=ax.transAxes, horizontalalignment='left',
                        verticalalignment='bottom', bbox=dict(alpha=0.8, facecolor='w', edgecolor='none', pad=1.2))

        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid('minor')
        plt.tight_layout()
        return ax, fig

    def add_total_volume_t(self, mu=None, fig=None, ax=None, lbl=None, t_mod=None, rel=False, alpha=1):
        if self.p.dim != 2:
            return ax, fig
        if fig is None or ax is None:
            raise ValueError("Both 'fig' and 'ax' must be provided. Please supply them using 'plot_all_moments' or 'plot_total_volume_t'.")

        mu = self.mu_pbe if mu is None else mu
        tp = self.p.t_vec if t_mod is None else t_mod
        vol = mu[1, 0, :] + mu[0, 1, :]

        if lbl is None:
            lbl = 'dPBE_mod'

        if rel:
            vol = vol / (vol[0] + MIN)
        ax, fig = pt.plot_data(tp, vol, fig=fig, ax=ax, alpha=alpha,
                               lbl=lbl, clr=c_KIT_green, mrk='v', mrkedgecolor='k')
        return ax, fig
          
    def plot_moment_t(self, mu_as=None, mu_pbe=None, mu_mc=None, std_mu_mc=None, t_mod=None, i=0, j=0, fig=None, ax=None, label=None,
                      labelpos='sw', rel=False, alpha=1):
        
        if fig is None or ax is None:
            fig=plt.figure()    
            ax=fig.add_subplot(1,1,1)   
        
        mu_as = self.mu_as if mu_as is None else mu_as
        mu_pbe = self.mu_pbe if mu_pbe is None else mu_pbe
        mu_mc = self.mu_mc if mu_mc is None else mu_mc
        std_mu_mc = self.std_mu_mc if std_mu_mc is None else std_mu_mc
        tp = self.p.t_vec if t_mod is None else t_mod
            
        if rel:
            ylbl = 'Relative Moment $\mu_{' + f'{i}{j}' + '}\,/\,\mu_{' + f'{i}{j}' + '}(0)$ / $-$'
        else:
            ylbl = 'Moment $\mu_{' + f'{i}{j}' + '}$ / '+'$m^{3\cdot'+str(i+j)+'}$'
            
        if mu_as is not None:
            if rel: mu_as[i,j,:] = mu_as[i,j,:]/(mu_as[i,j,0] + MIN)
            ax, fig = pt.plot_data(tp,mu_as[i,j,:], fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   ylbl=ylbl, alpha=alpha,
                                   lbl='Analytical Solution',clr='k',mrk='o')

        if mu_pbe is not None:
            if rel: mu_pbe[i,j,:] = mu_pbe[i,j,:]/mu_pbe[i,j,0]
            ax, fig = pt.plot_data(tp,mu_pbe[i,j,:], fig=fig, ax=ax,
                                   xlbl='time  $t$ / $s$',
                                   # ylbl=ylbl, lbl='dPBE, $N_{\mathrm{S}}='+str(self.p.NS)+'$',
                                   ylbl=ylbl, lbl='dPBE',
                                   clr=c_KIT_green,mrk='^', alpha=alpha, mrkedgecolor='k')
        
        if mu_mc is not None:
            if rel: 
                if std_mu_mc is not None:
                    std_mu_mc[i,j,:] = std_mu_mc[i,j,:]/(mu_mc[i,j,0] + MIN)
                mu_mc[i,j,:] = mu_mc[i,j,:]/(mu_mc[i,j,0] + MIN)
            
            if std_mu_mc is not None:
                ax, fig = pt.plot_data(tp,mu_mc[i,j,:], err=std_mu_mc[i,j,:], fig=fig, ax=ax,
                                       xlbl='time  $t$ / $s$',
                                       # ylbl=ylbl, lbl='MC, $N_{\mathrm{MC}}='+str(self.N_MC)+'$',
                                       ylbl=ylbl, lbl='MC',
                                       clr=c_KIT_red,mrk='s', alpha=alpha, mrkedgecolor='k')
            else:
                ax, fig = pt.plot_data(tp,mu_mc[i,j,:], fig=fig, ax=ax,
                                       xlbl='time  $t$ / $s$',
                                       # ylbl=ylbl, lbl='MC, $N_{\mathrm{MC}}='+str(self.N_MC)+'$',
                                       ylbl=ylbl, lbl='MC',
                                       clr=c_KIT_red,mrk='s', alpha=alpha, mrkedgecolor='k')
            
        ## add moments from QMOM
        if i == 1 and j == 1:
            mu_pbm = self.mu_pbm[:,:,1:]
        else:
            mu_pbm = self.mu_pbm
        if rel:
            mu_pbm[i,j,:] = mu_pbm[i,j,:]/(mu_pbm[i,j,0] + MIN)
        ax, fig = pt.plot_data(tp,mu_pbm[i,j,:], fig=fig, ax=ax,
                               xlbl='time  $t$ / $s$',
                               # ylbl=ylbl, lbl='QMOM, $M_{\mathrm{order}}='+str(self.mom_order)+'$',
                               ylbl=ylbl, lbl='QMOM',
                               clr=c_KIT_blue,mrk='D', alpha=alpha, mrkedgecolor='k')
        # if std_mu_mc is not None:
        #     ax.errorbar(tp,mu_mc[i,j,:],yerr=std_mu_mc[i,j,:],fmt='none',color=c_KIT_red,
        #                 capsize=plt.rcParams['lines.markersize']-2,alpha=alpha,zorder=0, mec ='k')
            
        # Adjust y scale in case of first moment
        if i+j == 1 and mu_as is not None and mu_pbe is not None and mu_mc is not None:
            ax.set_ylim([np.min([mu_pbe[i,j,:]])*0.9,np.max([mu_pbe[i,j,:]])*1.1])
            # ax.set_ylim([np.min([mu_pbe[i,j,:],mu_as[i,j,:],mu_mc[i,j,:]])*0.9,
            #              np.max([mu_pbe[i,j,:],mu_as[i,j,:],mu_mc[i,j,:]])*1.1])
        elif i+j == 1 and mu_as is not None:
            ax.set_ylim([np.min([mu_as[i,j,:]])*0.9,np.max([mu_as[i,j,:]])*1.1])
        elif i+j == 1 and mu_pbe is not None:
            ax.set_ylim([np.min([mu_pbe[i,j,:]])*0.9,np.max([mu_pbe[i,j,:]])*1.1])
        elif i+j == 1 and mu_mc is not None:
            ax.set_ylim([np.min([mu_mc[i,j,:]])*0.9,np.max([mu_mc[i,j,:]])*1.1])
        
        if label is not None:
            if labelpos == 'se':
                ax.text(0.98,0.02,label,transform=ax.transAxes,horizontalalignment='right',
                        verticalalignment='bottom',bbox=dict(alpha=0.8,facecolor='w', edgecolor='none',pad=1.2))
            else:                
                ax.text(0.02,0.02,label,transform=ax.transAxes,horizontalalignment='left',
                        verticalalignment='bottom',bbox=dict(alpha=0.8,facecolor='w', edgecolor='none',pad=1.2))
            
        # For moments larger 0 and 1 scale y axis logarithmically
        if i+j >= 2:
            ax.set_yscale('log')
        
        
        ax.yaxis.set_major_formatter(ScalarFormatter())
        
        ax.grid('minor')
        plt.tight_layout()   
        # plt.show()
        
        return ax, fig
    
    def add_moment_t(self, mu=None, fig=None, ax=None, i=0, j=0, lbl=None, t_mod=None, rel=False, alpha=1):
        if fig is None or ax is None:
            raise ValueError("Both 'fig' and 'ax' must be provided. Please supply them using 'plot_all_moments' or 'plot_moment_t'.")
        mu = self.mu_pbe if mu is None else mu
        tp = self.p.t_vec if t_mod is None else t_mod
            
        if lbl is None:
            # lbl = 'dPBE, $N_{\mathrm{S}}='+str(self.p.NS)+'$'
            lbl = 'dPBE_mod'
        
        if rel: mu[i,j,:] = mu[i,j,:]/mu[i,j,0]
        ax, fig = pt.plot_data(tp,mu[i,j,:], fig=fig, ax=ax, alpha=alpha,
                               lbl=lbl,clr=c_KIT_green,mrk='v', mrkedgecolor='k')
        # plt.show()
        return ax, fig
    
    def show_plot(self):
        if self.fig1 is not None and self.ax1 is not None:
            plt.figure(dpi=300)
            plt.show()
        else:
            raise ValueError("No plot has been initialized to display.")
