import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

plt.close('all')

#%% Yaw model configuration
model = "Coleman"
model = "Øye"
model = "Branlard"
model = "SR"
model = "Non"

model = "SR"

#%% Wind turbine model dataset
turbine_configs = {
    "NREL_5MW": {
        "R": 63.0,
        "polar_path": "PolarData/NREL5MW",
        "blade_file": "Geometry/bladedat_NREL5MW.txt",
        "B": 3,
        "nElm": 40,
        "overhang": 5.0,
    },
    "IEA_15MW": {
        "R": 120.0,
        "polar_path": "PolarData/IEA15MW",
        "blade_file": "Geometry/bladedat_IEA15MW.txt",
        "B": 3,
        "nElm": 49,
        "overhang": 11.35,
    },
}
    
#%% Wind turbine configuration
WT  = "NREL_5MW"   # NREL_5MW, IEA_15MW
cfg = turbine_configs[WT]

#%% Operating state & Geometry configuration 
R    = cfg["R"]
B    = cfg["B"]
nElm = cfg["nElm"]

# V0  = 11.4
# TSR = 7.0

V0  = 8.0
TSR = 7.55

# V0  = 15.0
# TSR = 5.32

# V0  = 9.0
# TSR = 9.0

w   = TSR*V0/R # [rad/s]

rho = 1.225

yaw = 5
dt = np.deg2rad(1)/w
N  = int(650.1/dt) # N = 15001
N  = 15001
# N  = 150

blade = np.loadtxt(cfg["blade_file"])

rNode = blade[:, 0]
rElm  = rNode[:-1] + (rNode[1:] - rNode[:-1])/2

spanLength    = (rNode[1] - rNode[0])
TotalLength   = R - rNode[0]
root_distance = (rElm - rNode[0])/TotalLength # first node to hub center(0)

cNode = blade[:, 1]
cElm  = cNode[:-1]+(cNode[1:] - cNode[:-1])/2

betaNode = -np.deg2rad(blade[:, 2]) 
betaElm  = betaNode[:-1] + (betaNode[1:] - betaNode[:-1])/2

theta_yaw  = yaw * np.pi / 180

if theta_yaw==0:
   theta0 = np.pi
else:
   theta0 = -np.pi/2
   
#%% Load airfoil data
alpha_airfoil = np.zeros((360*2+1, nElm))
cl_airfoil    = np.zeros_like(alpha_airfoil)
cd_airfoil    = np.zeros_like(alpha_airfoil)

for section in range(nElm):
    filename = f'{cfg["polar_path"]}/polarsSection_{section+1}'
    with open(filename, 'r') as f:
        lines = f.readlines()[2:]
    TabData = []
    for line in lines:
        cleaned = line.strip().replace('(', '').replace(')', '')
        values  = cleaned.split()
        TabData.append([float(v) for v in values])
    TabData = np.array(TabData)
    alpha_airfoil[:, section] = np.deg2rad(TabData[:, 0])
    cl_airfoil[:, section]    = TabData[:, 1]
    cd_airfoil[:, section]    = TabData[:, 2]

#%% Transformation matrices Note: Positive y is pointing towards left, the yaw rotation matrix here is relative to y pointing towards right
a1 = np.array([[1, 0, 0], 
               [0, np.cos(theta_yaw), np.sin(theta_yaw)], 
               [0, -np.sin(theta_yaw), np.cos(theta_yaw)]])

theta_blade_1 = np.zeros(N)
theta_blade_2 = np.zeros(N)
theta_blade_3 = np.zeros(N)

# Azimuth
theta_blade_1[0] = 0
theta_blade_2[0] = 2 * np.pi / 3
theta_blade_3[0] = 4 * np.pi / 3

#%% Initialize - blade scale
an = np.zeros((nElm, 3))
at = np.zeros((nElm, 3))

Vprime = np.zeros((nElm, 3))

Vni = np.zeros((nElm, 3))
Vti = np.zeros((nElm, 3))
Vni_old = np.zeros((nElm, 3))
Vti_old = np.zeros((nElm, 3))
Vni_qs  = np.zeros((nElm, 3))
Vti_qs  = np.zeros((nElm, 3))
Vni_qs_old = np.zeros((nElm, 3))
Vti_qs_old = np.zeros((nElm, 3))
Vi_int_n_old = np.zeros((nElm, 3))
Vi_int_t_old = np.zeros((nElm, 3))

if model == "Branlard":
    # Branlard's model
    Vni_r = np.zeros((nElm, 3))
    Vni_l = np.zeros((nElm, 3))
    Vti_t = np.zeros((nElm, 3))
    Vti_l = np.zeros((nElm, 3))

alpha = np.zeros((nElm, 3))
phi   = np.zeros((nElm, 3))
F     = np.zeros((nElm, 3))

Vrel   = np.zeros((nElm, 3))
Vrel_n = np.zeros((nElm, 3))
Vrel_t = np.zeros((nElm, 3))

RtSpd = np.zeros((nElm, 3))

Cl = np.zeros((nElm, 3))
Cd = np.zeros((nElm, 3))
Cn = np.zeros((nElm, 3))
Ct = np.zeros((nElm, 3))

fn = np.zeros((nElm, 3))
ft = np.zeros((nElm, 3))

Mflap_Elm = np.zeros((nElm, 3)) 
Medge_Elm = np.zeros((nElm, 3)) 
Myaw_Elm  = np.zeros((nElm, 3)) 

#%% Initialize - time scale 
time_series = np.zeros(N-1)

T  = np.zeros((N-1, 3))
Mr = np.zeros((N-1, 3))
P  = np.zeros((N-1, 3))

P_sum     = np.zeros(N-1)
T_sum     = np.zeros(N-1)
Mr_sum    = np.zeros(N-1)
M_yaw_sum = np.zeros(N-1)

M_flap = np.zeros((N-1, 3))
M_edge = np.zeros((N-1, 3))
M_yaw  = np.zeros((N-1, 3))

CT = np.zeros((N-1, 1))
CP = np.zeros((N-1, 1))
CT_for_yaw_model = np.zeros((N-1, 1))

Vni_mean = np.zeros((N-1, nElm))
#%% Initialize - For data saving
# For azimuth averaging
num_samples_per_Aziangle = 20
azimuth_bins = np.arange(1, 361, 1)

# Initialize data storage for all radial positions
data_storage = {
    str(round(radius, 2)): {
        'fn': {bin_: [] for bin_ in azimuth_bins},
        'ft': {bin_: [] for bin_ in azimuth_bins},
        'Vni': {bin_: [] for bin_ in azimuth_bins},
        'Vti': {bin_: [] for bin_ in azimuth_bins},
        'Vrel': {bin_: [] for bin_ in azimuth_bins},
        'an': {bin_: [] for bin_ in azimuth_bins},
        'at': {bin_: [] for bin_ in azimuth_bins},
        'AOA':{bin_: [] for bin_ in azimuth_bins},
        'phi':{bin_: [] for bin_ in azimuth_bins},
        'F': {bin_: [] for bin_ in azimuth_bins},
        'RtSpd': {bin_: [] for bin_ in azimuth_bins},
        'Cl':{bin_: [] for bin_ in azimuth_bins},
        'Cd':{bin_: [] for bin_ in azimuth_bins},
        'Cn':{bin_: [] for bin_ in azimuth_bins},
        'Ct':{bin_: [] for bin_ in azimuth_bins},
        'Vn':{bin_: [] for bin_ in azimuth_bins},
        'Vt':{bin_: [] for bin_ in azimuth_bins},
        'Mflap_Elm':{bin_: [] for bin_ in azimuth_bins},
        'Medge_Elm':{bin_: [] for bin_ in azimuth_bins},
        'Myaw_Elm' :{bin_: [] for bin_ in azimuth_bins},
    } for radius in rElm
}

#%% BEM Loop 
start_time = time.time()

for n in range(N-1):
    current_time = n * dt
    
    time_series[n] = current_time
    
    theta_blade_1[n+1] = theta_blade_1[n] + w * dt
    theta_blade_2[n+1] = theta_blade_1[n+1] + 2 * np.pi / 3
    theta_blade_3[n+1] = theta_blade_1[n+1] + 4 * np.pi / 3
    
    bladetheta = [theta_blade_1[n+1], theta_blade_2[n+1], theta_blade_3[n+1]]
      
    for j in range(3):
       
        theta_blade = bladetheta[j]
        
        #Notes: The last coordiate is rotating with blade. 
        #The azimuth here whether clock or couter only change raidal flow V04[0] nad is not used in this code
        a23 = np.array([[np.cos(theta_blade), np.sin(theta_blade), 0],   
                        [-np.sin(theta_blade), np.cos(theta_blade), 0],
                        [0, 0, 1]])
        
        a41 = (a23 @ a1).T
        V04 = a41.T @ np.array([0, 0, V0])
        
        V0_t = V04[1]
        V0_n = V04[2]
        
        for i in range(nElm):
            RtSpd[i,j]  = w * rElm[i]
            Vrel_n[i,j] = V0_n + Vni[i, j]
            Vrel_t[i,j] = -(V0_t + Vti[i, j] - RtSpd[i,j]) # Important: positive y is towards left
            
            Vrel[i, j]  = np.sqrt(Vrel_t[i,j]**2 + Vrel_n[i,j]**2)
            
            if Vrel_t[i,j] > 0:
                phi[i, j] = np.arctan(Vrel_n[i,j] / Vrel_t[i,j])
            if Vrel_t[i,j] < 0:
                phi[i, j] = np.pi + np.arctan(Vrel_n[i,j] / Vrel_t[i,j])
            
            alpha[i,j] = phi[i, j] - betaElm[i]

            # Prandtl’s tip & root corrections
            phi[i, j] = max(0.01, phi[i, j])
            f = 2 / np.pi * np.arccos(np.exp(-B / 2 * (1.0/root_distance[i] - 1) / np.sin(phi[i, j]) ))
            tipDist = 1.0 - root_distance[i]
            F[i,j] = f * 2 / np.pi * np.arccos(np.exp(-B / 2 * (1.0/tipDist-1) / np.sin(phi[i, j])) )
            
            
            cl_interp = interp1d(alpha_airfoil[:,i], cl_airfoil[:,i], kind='linear', bounds_error=False, fill_value=np.nan)
            cd_interp = interp1d(alpha_airfoil[:,i], cd_airfoil[:,i], kind='linear', bounds_error=False, fill_value=np.nan)
            
            cl_val = cl_interp(alpha[i,j]) * F[i,j]
            cd_val = cd_interp(alpha[i,j]) * F[i,j]
            
            Cl[i, j] = cl_val
            Cd[i, j] = cd_val

            Cn[i, j] = cl_val * np.cos(phi[i, j]) + cd_val * np.sin(phi[i, j])
            Ct[i, j] = cl_val * np.sin(phi[i, j]) - cd_val * np.cos(phi[i, j])
            
            l = 0.5 * rho * Vrel[i, j]**2 * cElm[i] * cl_val
            d = 0.5 * rho * Vrel[i, j]**2 * cElm[i] * cd_val
            
            fn[i, j] = l * np.cos(phi[i, j]) + d * np.sin(phi[i, j])
            ft[i, j] = l * np.sin(phi[i, j]) - d * np.cos(phi[i, j])
            
            # Compute element moment
            y_pos           = rElm[i] * np.cos(bladetheta[j] + np.pi/2)
            Mflap_Elm[i, j] = (rElm[i]-0)*fn[i,j]
            Medge_Elm[i, j] = (rElm[i]-0)*ft[i,j]
            Myaw_Elm[i, j]  = y_pos * fn[i,j] - cfg["overhang"] * ft[i,j] * np.cos(bladetheta[j])
            
            a = -Vni[i, j] / V0 /np.cos(theta_yaw)
            
            # Glauert correction for high values of a
            if a <= 1/3:
                fg = 1
            else:
                fg = 1/4 * (5 - 3 * a)

            Vprime[i, j] = np.sqrt(V0_t**2 + (V0_n + fg * Vni[i, j])**2)
            
            # Blade element theory == Momentum theory
            Vni_qs[i, j] = -B * fn[i, j] / (4 * np.pi * rho * rElm[i] * Vprime[i, j])
            Vti_qs[i, j] = -B * ft[i, j] / (4 * np.pi * rho * rElm[i] * Vprime[i, j])
            
            tau1 = 1.1 / (1 - 1.3 * min(a, 0.5)) * R / V0
            tau2 = (0.39 - 0.26 * (rElm[i] / R)**2) * tau1
            
            H_z = Vni_qs[i, j] + 0.6 * tau1 * (Vni_qs[i, j] - Vni_qs_old[i, j]) / dt
            H_y = Vti_qs[i, j] + 0.6 * tau1 * (Vti_qs[i, j] - Vti_qs_old[i, j]) / dt
            
            Wint_z = H_z + (Vi_int_n_old[i, j] - H_z) * np.exp(-dt / tau1)
            Wint_y = H_y + (Vi_int_t_old[i, j] - H_y) * np.exp(-dt / tau1)
            
            Vi_int_n_old[i, j] = Wint_z
            Vi_int_t_old[i, j] = Wint_y
            
            Vni[i, j] = Vi_int_n_old[i, j] + (Vni_old[i, j] - Wint_z) * np.exp(-dt / tau2)
            Vti[i, j] = Vi_int_t_old[i, j] + (Vti_old[i, j] - Wint_y) * np.exp(-dt / tau2)
            
            Vni_old[i, j] = Vni[i, j]
            Vti_old[i, j] = Vti[i, j]
            
            Vni_qs_old[i, j] = Vni_qs[i, j] 
            Vti_qs_old[i, j] = Vti_qs[i, j]
                
    # Rotor averaged skewed wake angle
    chi = np.arctan(V0*np.sin(theta_yaw)/(V0*np.cos(theta_yaw) + np.mean(Vni))) 
     
    # Yaw corrections
    if model in ("Non"):
        for j in range(3):   
             for i in range(nElm):              
                an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                at[i, j] = -Vti[i, j]/w/rElm[i]
                
    if model in ("Coleman"):
        for j in range(3):   
             for i in range(nElm):              
                Vni[i,j]  = np.mean(Vni[i,:])*(1+rElm[i]/R*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                Vti[i,j]  = np.mean(Vti[i,:])*(1+rElm[i]/R*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                
                an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                at[i, j] = -Vti[i, j]/w/rElm[i]
        
    elif model in ("Øye"):     
            for j in range(3):   
                 for i in range(nElm):              
                    K = rElm[i]/R 
                    Vni[i,j]  = np.mean(Vni[i,:])*(1+(K+0.4*K**3+0.4*K**5)*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                    Vti[i,j]  = np.mean(Vti[i,:])*(1+(K+0.4*K**3+0.4*K**5)*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                    
                    an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                    at[i, j] = -Vti[i, j]/w/rElm[i] 
                    
    elif model in ("Branlard"):       
        for j in range(3):  
            for i in range(nElm):
                Vni[i,j]  = np.mean(Vni[i,:])*(1+rElm[i]/R*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                Vti[i,j]  = np.mean(Vti[i,:])/(1-np.cos(bladetheta[j]+theta0)*np.sin(chi))*np.cos(chi)
        
                an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                at[i, j] = -Vti[i, j]/w/rElm[i]
        
        # Calculate radial-averaged circulation
        gamma_total = 0
        for j in range(3):  
            integrand = 0
            for i in range(nElm):
                integrand += 0.5 * Vrel[i,j] * cElm[i] * Cl[i,j] * spanLength # Gamma = L / rho V （Kutta–Joukowski）
                
                Vni[i,j]  = np.mean(Vni[i,:])*(1+rElm[i]/R*np.tan(chi/2)*np.cos(bladetheta[j]+theta0))
                Vti[i,j]  = np.mean(Vti[i,:])/(1-np.cos(bladetheta[j]+theta0)*np.sin(chi))*np.cos(chi)
            
            gamma_total += integrand / TotalLength
        
        # helix pitch
        h = 2*np.pi*R/7*np.cos(chi)
        
        gamma_r = -gamma_total
        gamma_t = -gamma_total/h/np.cos(chi)
        gamma_l = gamma_total/2/np.pi/R
            
        for j in range(3):   
            psi = bladetheta[j]+theta0
            for i in range(nElm):     
                #Tangential vorticity
                Vti_t[i,j] = -np.tan(chi/2)*np.sin(psi)*Vni[i,j] 
                #Root vortex
                Vni_r[i,j] = gamma_r*np.sin(psi)*np.sin(chi)/4/np.pi/rElm[i]/(1-np.cos(psi)*np.sin(chi))
                # longitudial vorticity
                r_tilde = rElm[i]/R
                Gl = 0.1*(r_tilde+7*r_tilde**5)
                Fl = 0.1*(r_tilde-2*r_tilde**3 + 6*r_tilde**5)
                Vti_0 = gamma_l*(np.sqrt(1+np.tan(chi)**2)-1)/2/np.tan(chi)
                Vni_l[i,j] = -gamma_l*Fl*np.tan(chi/2)**2*np.sin(2*psi)
                
                sec_chi_2 = 1 / (np.cos(chi/2)**2)
                Vti_l[i,j] = Vti_0*(1+Gl-Fl*sec_chi_2)*np.cos(psi) 
                
                # Total induced velocity
                Vni[i,j] = Vni[i,j] + Vni_r[i,j] + Vni_l[i,j]
                Vti[i,j] = Vti_t[i,j] + Vti[i,j] + Vti_l[i,j]
                
                an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                at[i, j] = -Vti[i, j]/w/rElm[i]
        
    elif model in ("SR"):
        for j in range(3):  
            for i in range(nElm):
                
                r_tilde = rElm[i]/R
                
                fnsum_for_yaw_model = 0
                
                for jj in range(3):
                    for ii in range(nElm):
                        fnsum_for_yaw_model += fn[ii, jj]* spanLength
                        
                CT_for_yaw_model[n] = fnsum_for_yaw_model/(0.5*rho*(V0*np.cos(theta_yaw))**2*np.pi*R**2)
                Ct_radial = np.sum(fn[i, :])  / (0.5*rho*(V0*np.cos(theta_yaw))**2*np.pi*R)
                
                x0, x1, x2, x3, x4, x5, x6, x7 = r_tilde, np.sin(bladetheta[j]), np.cos(bladetheta[j]), np.tan(theta_yaw), np.sin(theta_yaw), np.cos(theta_yaw), np.tan(theta_yaw/2), Ct_radial
                
                ##########################################Normal#########################################
                ## Vni_09_Cplx_52
                f = (x1 * x6 * (( ( x0 * 106.80375 ) / ( ( x0 + 0.36937684 ) + ( x7**2 ) ) ) * ( ( x0 - 0.5726814 )**3 )+ ( x0**3 ))
                    + 0.9939384 - (( x2 * x6 ) / ( x2 * ( x1 + ( x4 * x7 ) ) + 1.4627168 )* (( x0 - ( 0.035442535 / x0 ) )**3+ ( ( x5 - x0 ) * 1.2746992 )**3)))
                Vni[i,j] = np.mean(Vni[i,:]) * f
                
                ##########################################Tangential#########################################
                # Vti_06_Cplx_48

                f = (x4 / 1.7395667) * (2.6683252 * (x2 + x1 * x0) + ((0.26197535 - 1.8801843*x0 + (x7 + 0.23664984)/(0.103440575 / x0**3) - (x6 + x4) * x1 * (0.23230551 - 2*x0))
                    / ((x7 - 0.050393317*x5) / x2))) + 1.0024041
                Vti[i,j] = np.mean(Vti[i,:]) * f

                an[i, j] = -Vni[i, j]/V0/np.cos(theta_yaw)
                at[i, j] = -Vti[i, j]/w/rElm[i]
            
    for j in range(3):   
        # Record Blade 1
        if j == 0:
            theta_blade = bladetheta[j]
            azimuth     = np.rad2deg(theta_blade) % 360
            bin_idx     = np.digitize(azimuth, azimuth_bins)-1
            current_bin = azimuth_bins[bin_idx]
             
            for i in range(nElm):
                radius_key = str(round(rElm[i], 2))
                
                data_storage[radius_key]['fn'][current_bin].append(fn[i, j])
                data_storage[radius_key]['ft'][current_bin].append(ft[i, j])
                data_storage[radius_key]['Vni'][current_bin].append(Vni[i, j])
                data_storage[radius_key]['Vti'][current_bin].append(Vti[i, j])
                data_storage[radius_key]['Vrel'][current_bin].append(Vrel[i, j])
                data_storage[radius_key]['an'][current_bin].append(an[i, j])
                data_storage[radius_key]['at'][current_bin].append(at[i, j])
                data_storage[radius_key]['AOA'][current_bin].append(alpha[i, j])
                data_storage[radius_key]['phi'][current_bin].append(phi[i, j])
                data_storage[radius_key]['F'][current_bin].append(F[i, j])
                data_storage[radius_key]['RtSpd'][current_bin].append(RtSpd[i,j])
                data_storage[radius_key]['Cl'][current_bin].append(Cl[i, j])
                data_storage[radius_key]['Cd'][current_bin].append(Cd[i, j])
                data_storage[radius_key]['Cn'][current_bin].append(Cn[i, j])
                data_storage[radius_key]['Ct'][current_bin].append(Ct[i, j])
                data_storage[radius_key]['Vn'][current_bin].append(Vrel_n[i, j])
                data_storage[radius_key]['Vt'][current_bin].append(Vrel_t[i, j])
                data_storage[radius_key]['Mflap_Elm'][current_bin].append(Mflap_Elm[i, j])
                data_storage[radius_key]['Medge_Elm'][current_bin].append(Medge_Elm[i, j])   
                data_storage[radius_key]['Myaw_Elm'][current_bin].append(Myaw_Elm[i, j])  
      
        fnsum = 0
        ftsum = 0
        # fn[-1, j] = 0
        # ft[-1, j] = 0
        Mf_int = 0
        Me_int = 0
        My_int = 0
        
        for i in range(nElm):
            y_pos = rElm[i] * np.cos(bladetheta[j] + np.pi/2) # y is pointing towards left
            
            My_int += (y_pos * fn[i,j] - cfg["overhang"] * ft[i,j] * np.cos(bladetheta[j])) * spanLength 
            Mf_int += (rElm[i]-0)*fn[i,j]*spanLength
            Me_int += (rElm[i]-0)*ft[i,j]*spanLength
            
            fnsum += fn[i, j]* spanLength
            ftsum += rElm[i] * ft[i, j] * spanLength
        
        # Blade performance
        T[n, j]  = fnsum 
        Mr[n, j] = ftsum
        P[n, j]  = Mr[n, j] * w
        M_yaw[n, j]  = My_int
        M_edge[n, j] = Me_int
        M_flap[n, j] = Mf_int
        
    # Turbine performance
    T_sum[n]     = np.sum(T[n, :]) / 1e6
    Mr_sum[n]    = np.sum(Mr[n, :]) / 1e6
    P_sum[n]     = np.sum(P[n, :]) / 1e6
    M_yaw_sum[n] = np.sum(M_yaw[n, :])
    
    CT[n] = T_sum[n]/(0.5*rho*(V0*np.cos(theta_yaw))**2*np.pi*R**2) * 1e6
    CP[n] = P_sum[n]/(0.5*rho*(V0*np.cos(theta_yaw))**3*np.pi*R**2) * 1e6
    
end_time = time.time()

print(f"Calculation time: {end_time - start_time:.2f} seconds")

#%% Data saving - Blade scale
all_data = []

# Get all available radii from data_storage
available_radii = [float(r) for r in data_storage.keys()]

for actual_radius in available_radii:
    radius_key = str(actual_radius)
    
    # Initialize lists for this radius
    radius_azimuths = []
    radius_an = []
    radius_at = []
    radius_fn = []
    radius_ft = []
    radius_Vni  = []
    radius_Vti  = []  
    radius_Vrel = [] 
    radius_AOA = []
    radius_phi = []
    radius_F     = []
    radius_RtSpd = []
    radius_Cl = []
    radius_Cd = []
    radius_Cn = []
    radius_Ct = []
    radius_Vn = []
    radius_Vt = []
    radius_Mflap_Elm = []
    radius_Medge_Elm = []
    radius_Myaw_Elm  = []
    
    # Collect data
    for bins in azimuth_bins:
        if len(data_storage[radius_key]['an'][bins]) > 0:
            radius_azimuths.append(bins)
            radius_an.append(np.mean(data_storage[radius_key]['an'][bins][-num_samples_per_Aziangle:]))
            radius_at.append(np.mean(data_storage[radius_key]['at'][bins][-num_samples_per_Aziangle:]))
            radius_fn.append(np.mean(data_storage[radius_key]['fn'][bins][-num_samples_per_Aziangle:]))
            radius_ft.append(np.mean(data_storage[radius_key]['ft'][bins][-num_samples_per_Aziangle:]))
            radius_Vni.append(np.mean(data_storage[radius_key]['Vni'][bins][-num_samples_per_Aziangle:]))
            radius_Vti.append(np.mean(data_storage[radius_key]['Vti'][bins][-num_samples_per_Aziangle:]))       
            radius_Vrel.append(np.mean(data_storage[radius_key]['Vrel'][bins][-num_samples_per_Aziangle:]))            
            radius_AOA.append(np.mean(data_storage[radius_key]['AOA'][bins][-num_samples_per_Aziangle:]))
            radius_phi.append(np.mean(data_storage[radius_key]['phi'][bins][-num_samples_per_Aziangle:]))
            radius_F.append(np.mean(data_storage[radius_key]['F'][bins][-num_samples_per_Aziangle:]))
            radius_RtSpd.append(np.mean(data_storage[radius_key]['RtSpd'][bins][-num_samples_per_Aziangle:]))
            radius_Cl.append(np.mean(data_storage[radius_key]['Cl'][bins][-num_samples_per_Aziangle:]))
            radius_Cd.append(np.mean(data_storage[radius_key]['Cd'][bins][-num_samples_per_Aziangle:]))
            radius_Cn.append(np.mean(data_storage[radius_key]['Cn'][bins][-num_samples_per_Aziangle:]))
            radius_Ct.append(np.mean(data_storage[radius_key]['Ct'][bins][-num_samples_per_Aziangle:]))            
            radius_Vn.append(np.mean(data_storage[radius_key]['Vn'][bins][-num_samples_per_Aziangle:]))
            radius_Vt.append(np.mean(data_storage[radius_key]['Vt'][bins][-num_samples_per_Aziangle:]))
            radius_Mflap_Elm.append(np.mean(data_storage[radius_key]['Mflap_Elm'][bins][-num_samples_per_Aziangle:]))
            radius_Medge_Elm.append(np.mean(data_storage[radius_key]['Medge_Elm'][bins][-num_samples_per_Aziangle:]))
            radius_Myaw_Elm.append(np.mean(data_storage[radius_key]['Myaw_Elm'][bins][-num_samples_per_Aziangle:]))

    # Sort by azimuth (reversed as in your plot)
    sort_idx = np.argsort(radius_azimuths)[::-1]
    azimuths_sorted = np.array(radius_azimuths)[sort_idx]
    an_sorted = np.array(radius_an)[sort_idx]
    at_sorted = np.array(radius_at)[sort_idx]
    fn_sorted = np.array(radius_fn)[sort_idx]
    ft_sorted = np.array(radius_ft)[sort_idx]
    Vni_sorted = np.array(radius_Vni)[sort_idx]
    Vti_sorted = np.array(radius_Vti)[sort_idx]
    Vrel_sorted = np.array(radius_Vrel)[sort_idx]
    AOA_sorted = np.rad2deg(np.array(radius_AOA)[sort_idx])
    phi_sorted = np.array(radius_phi)[sort_idx]
    F_sorted = np.array(radius_F)[sort_idx]
    RtSpd_sorted = np.array(radius_RtSpd)[sort_idx]
    Cl_sorted = np.array(radius_Cl)[sort_idx]
    Cd_sorted = np.array(radius_Cd)[sort_idx]
    Cn_sorted = np.array(radius_Cn)[sort_idx]
    Ct_sorted = np.array(radius_Ct)[sort_idx]    
    Vn_sorted = np.array(radius_Vn)[sort_idx]
    Vt_sorted = np.array(radius_Vt)[sort_idx]
    Mflap_Elm_sorted = np.array(radius_Mflap_Elm)[sort_idx]
    Medge_Elm_sorted = np.array(radius_Medge_Elm)[sort_idx]
    Myaw_Elm_sorted  = np.array(radius_Myaw_Elm)[sort_idx]
    
    # Create DataFrame for this radius
    df_radius = pd.DataFrame({
        f'azimuth_{actual_radius:.2f}m': azimuths_sorted,
        f'an_{actual_radius:.2f}m': an_sorted,
        f'at_{actual_radius:.2f}m': at_sorted,
        f'f_ref_n_{actual_radius:.2f}m': fn_sorted,
        f'f_ref_t_{actual_radius:.2f}m': ft_sorted,
        f'vni_{actual_radius:.2f}m': Vni_sorted,
        f'vti_{actual_radius:.2f}m': Vti_sorted,
        f'rel_vel_mag_{actual_radius:.2f}m': Vrel_sorted,
        f'alpha_deg_{actual_radius:.2f}m': AOA_sorted,
        f'phi_{actual_radius:.2f}m': phi_sorted,
        f'end_effect_factor{actual_radius:.2f}m': F_sorted,
        f'RtSpd{actual_radius:.2f}m': RtSpd_sorted,
        f'cl_{actual_radius:.2f}m': Cl_sorted,
        f'cd_{actual_radius:.2f}m': Cd_sorted,
        f'cn_{actual_radius:.2f}m': Cn_sorted,
        f'ct_{actual_radius:.2f}m': Ct_sorted,        
        f'vn_{actual_radius:.2f}m': Vn_sorted,
        f'vt_{actual_radius:.2f}m': Vt_sorted,
        f'Mflap_Elm_{actual_radius:.2f}m': Mflap_Elm_sorted,
        f'Medge_Elm_{actual_radius:.2f}m': Medge_Elm_sorted,
        f'Myaw_Elm_{actual_radius:.2f}m' : Myaw_Elm_sorted
    })
    
    all_data.append(df_radius)

# Combine all radii data into one DataFrame
final_df = pd.concat(all_data, axis=1)

# Define directory first
folder = f'../Results_SteadyBEM_PhaseAverage/{WT}/U_{V0}'  # e.g., 'results/', 'data/', etc.

# Make sure the folder exists
if not os.path.exists(folder):
    os.makedirs(folder)

# Save to CSV in that directory
csv_filename = os.path.join(folder, f'BEM_Element_{WT}_U{V0}_TSR{TSR}_Rho{rho}_Yaw{yaw}_{model}.csv')
final_df.to_csv(csv_filename, index=False)

print(f"Element data saved to {csv_filename}")

#%% Data saving - Rotor scale
rotor_filename = os.path.join(folder, f'BEM_Turbine_{WT}_U{V0}_TSR{TSR}_Rho{rho}_Yaw{yaw}_{model}.csv')
RotorPerformance = np.column_stack((time_series, T_sum, Mr_sum, P_sum, CT, CP, M_yaw_sum))
header = "Time,T_sum,Mr_sum,P_sum,CT,CP,M_yaw_sum"
np.savetxt(rotor_filename, RotorPerformance, header=header, delimiter=",", fmt="%.4f", comments='')
print(f"Rotor performance saved to {rotor_filename}")