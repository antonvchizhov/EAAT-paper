import numpy as np
import pickle
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from Pars_and_Functions11_numba import (Stim_5,S_AMPA,S_NMDA,S_NMDA_scalar,fEAAT2,fNMDA,Filter_Array,
                                        f_tau_diff,Residual,
                                        Interpolate_for_t,LoadExpData,sigmoid,half_sigmoid, System_of_ODEs)
from scipy.optimize import minimize


# Exp. data ************************************************************************************************************
# Exp. data ************************************************************************************************************
t_Exp_AMPA_con,  I_Exp_AMPA_con, \
t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, \
t_Exp_CC, V_Exp_CC, t_Exp_VC, I_Exp_VC, \
t_Exp_NMDA_TBOA,I_Exp_NMDA_TBOA_plus40,I_Exp_NMDA_TBOA_min40, \
t_Exp_NMDA,I_Exp_NMDA_plus40,I_Exp_NMDA_min40 = LoadExpData()
# **********************************************************************************************************************
# **********************************************************************************************************************

class Cell_pars:
    Vh: float
    VL: float
    Gs: float
    Vh2: float

def OneCompartment_VC(t, gAMPA, gNMDA, Vh, Mg):
    U = 0 * t + Vh
    IVC = 0*t
    for i in range(0,len(U)-1):
        IVC[i] = -gAMPA[i] * (U[i] - Vrev) \
                 -gNMDA[i] * fNMDA(U[i], Mg) * (U[i] - Vrev)          # pA
    return -IVC, U

def TwoCompartments_VC(t, gAMPA, gNMDA, Vh, tau_m, Gs, VL, l, gamma, Mg, Vrev):
    U = 0 * t + Vh
    # # Increment U within the interval [50, 100]
    # t1_index = np.argmax(t >= 50)
    # t2_index = np.argmax(t >= 100)
    # U[t1_index:t2_index] += 2.8 # like in Sergey's protocols
    # # ***
    Ud0_ = (VL + 2/l*Vh) / (1+2/l) # stationary solution of eq. for Ud
    Vrev_d_ = (VL + 2/l*Vrev) / (1+2/l) # stationary solution of eq. for Ud to get Vrev at dendrite
    Ud = 0*t + Ud0_
    IVC = 0*t
    Id  = 0*t
    Id_from_IVC = 0*t
    dt = t[1]-t[0]
    for i in range(0,len(Ud)-1):
        Id[i] = -gAMPA[i]                    * (U[i] - Vrev) \
                -gNMDA[i] * fNMDA(Ud[i], Mg) * (U[i] - Vrev)          # pA
        #*****************************************************************************
        Ud[i+1] = Ud[i] + dt/tau_m * (-(Ud[i]-VL) - 2/l*(Ud[i]-U[i]) + Id[i]/Gs/gamma)  #mV
        #*****************************************************************************
    return -2*Gs*gamma/l*(Ud-Ud0_), U, Ud, Id

def OneCompartment_CC__given_IVC(t, IVC, Vh, tau_m, Gs, VL):
    U = 0 * t + Vh
    dt = t[1]-t[0]
    for i in range(0,len(U)-1):
        # *******************************************************
        U[i + 1] = U[i] + dt / tau_m * (-(U[i] - VL) + IVC[i]/Gs)
        # *******************************************************
    return U

def TwoCompartments_CC_given_IVC(t, IVC, Vh, tau_m, Gs, VL, l, gamma):
    U = 0 * t + Vh
    Ud0_ = (VL + 2/l*Vh) / (1+2/l) # stationary solution of eq. for Ud
    Ud = 0*t + Ud0_
    Id = 0*t
    dt = t[1]-t[0]
    for i in range(0,len(U)-1):
        dIVC_dt_ = (IVC[i+1]-IVC[i]) / dt
        Id[i] = tau_m*l/2 * dIVC_dt_ + (1+l/2)*(IVC[i]+Gs*(U[i]-VL)) + gamma*Gs/2*(U[i]-VL)  #pA  eq.(11) from Big Book, p.136
        #***********************************************************************************
        Ud[i+1] = Ud[i] + dt/tau_m * (-(Ud[i]-VL) - 2/l      *(Ud[i]-U[i]) + Id[i]/Gs/gamma)  #mV
        U[i+1]  = U[i]  + dt/tau_m * (-(U[i] -VL) + 2*gamma/l*(Ud[i]-U[i]))
        #***********************************************************************************
    return U, Ud, Id

# System of differential equations
#     nu_ = amplitude*Stim(t, t0, duration, ISI)
#     F_ = F
#     #*******************************************************************************************************************
#     dglU_dt       = (glU_perif - glU) / tau_glU          + F_*nu_#*D       #- EAAT      *fEAAT2(glU,      Na_e,Na_a)
#     dglU_perif_dt = (glU - glU_perif) / (tau_glU * beta) + (glU0 - glU_perif) / tau_diff - EAAT_perif*fEAAT2(glU_perif)
#     dF_dt = -(F-F0)/tau_F + H_F * (1-F) * glU_perif/28#muM
#     dD_dt = -(D- 1)/tau_D - H_D *  D    * S_AMPA(glU)
#     dmAMPA_dt = (- mAMPA + S_AMPA(glU) * D )/tau_AMPA
#     #*******************************************************************************************************************

def InitialConditions(params):
    # Initial conditions of the System of ODEs, assuming small glU and glU_perif for fEAAT2
    beta, tau_glU, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D = params
    t = np.linspace(0, 1000, 1000)
    y0 = [glU0,glU0,F0,1,0]   # y = [C_glu, C_glu_periph, F, D, mAMPA]
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, 0, 0, 0, 20, params), hmax=dt_max_ode)
    glU = sol[-1, 0]
    glU_perif = sol[-1, 1]
    F = sol[-1, 2]
    D = sol[-1, 3]
    mAMPA = sol[-1, 4]
    return glU, glU_perif, F, D, mAMPA


#*************
# Parameters
t0=2            #Stimulus
duration=1      #Stimulus
amplitude=42 #10 #mM/ms  #Stimulus
Nt_end = 10000
t_end =1000
dt_max_ode = 0.05

tau_AMPA = 4
tau_glU = 2 #8#13
tau_diff = 1900 #700 #ms
beta = 50 #33.5 #20#140
glU0=0.01 #0.005  muM steady-state concentration due to nonvesicular release when EAATs are blocked
EAAT_perif = 0.26 #0.22*10
tau_F = 5000 #210 #ms
tau_D = 500
H_F = 100/7 #4.5 #2#0.16 #1/ms                   # Facilitation
H_D = 0.01*10                                     # Depression
F0 = 0.2#*0.6

Vrev = 0 #mV
gmax_AMPA =24000 #14000#2900 #5600   #nS
gmax_NMDA = 55 #250   #nS
NMDA_07 = 1 #0.9 # fraction of receptor number on periphery versus center
#VL = -70 #mV
tau_m = 11 #13.7 #ms
#Gs = 8 #3.17 #nS
gamma = 2#2.63 #4.8
l = 1.1 #0.9
#Vh = -66 #mV
Mg = 1 #mM
IfOneOrTwoCompartments = 2

# AMPA in control
# Fig 3.3: Vh=-80, VL=-63, Gs=12, Vjunction=6.3              2019-07-05_001Group1Series18.abf (Cell 4)
Cell4 = Cell_pars()
Cell4.Vh, Cell4.VL, Cell4.Gs = [-86.3, -69.3, 12]
# NMDA in TBOA
# Fig 3.4: Vh=-20 mV,  VL=0, Rin=115MOhm, Vjunction=4.3      Data_sent_in_April2024\NMDA Polarity\TBOA\Pyr09\2019-12-18_001Group1Series19.atf
Cell9 = Cell_pars()
Cell9.Vh, Cell9.VL, Cell9.Gs = [-24.3, -4.3, 9]  # [-44.3, -4.3, 8.7]
# NMDA for +40 and -20
# Fig 3.4,3.5: Vh=-20 and +40, VL=-30, Rin=81MOhm, Vjunction=4.3  Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
# Fig 3.4,3.5: Vh=-20 and +40, VL=-30, Rin=81MOhm, Vjunction=4.3  Data_sent_in_April2024\NMDA Polarity\Control\Pyr09\2019-12-02_001Group1Series04.atf
Cell12 = Cell_pars()
Cell12.Vh2, Cell12.VL, Cell12.Gs = [35.7, -34.3, 8.2]
Cell12.Vh = -24.3
# CC-mode
# Fig. 3.1, 3.2: Vjunction=6.3                              Data_sent_in_April2024\VC vs CC\Control\Pyr04\2018-11-16_001Group1Series4_VC_av.atf
#                                                                                                     and 2018-11-16_001Group1Series5_CC_av_subthr.atf
Cell0 = Cell_pars()
Cell0.Vh, Cell0.VL, Cell0.Gs = [-70, -70, 8] #[-67, -67, 8.2]
#*************
# optimized values
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [128.7, 5300.87, 53.51, 2.55, 6977.12, 82.66, 1.0, 0.3, 91.98, 2.16, 1.39, 2.13, 337.64]
gmax_NMDA=100.0
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(157.32), np.float64(4080.6), np.float64(67.77), np.float64(1.88), np.float64(4830.0), np.float64(51.52), np.float64(1.66), np.float64(0.32), np.float64(158.82), np.float64(6.05), np.float64(1.37), np.float64(1.86), np.float64(203.67)]
glU0=5.0
tau_diff=100
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(122.99), np.float64(3691.21), np.float64(60.27), np.float64(2.97), np.float64(240.88), np.float64(39.58), np.float64(0.08), np.float64(0.18), np.float64(204.85), np.float64(5.44), np.float64(1.03), np.float64(1.73), np.float64(150.33)]
glU0=5.0
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU, EAAT_perif, beta= [np.float64(94.37), np.float64(3429.5), np.float64(5.24), np.float64(161.48), np.float64(0.24), np.float64(1.46), np.float64(187.11), np.float64(4.42), np.float64(0.1), np.float64(36.52)]
gmax_NMDA=100
gmax_NMDA, beta, tau_diff, glU0= [90, 40, 600, 3]
gmax_NMDA, beta, tau_diff, glU0, EAAT_perif= [np.float64(87.41), np.float64(48.47), np.float64(1622.96), np.float64(2.52), np.float64(0.28)]
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(132.38), np.float64(3095.18), np.float64(78.05), np.float64(2.98), np.float64(1757.54), np.float64(52.62), np.float64(2.59), np.float64(0.36), np.float64(32.21), np.float64(8.67), np.float64(1.15), np.float64(0.87), np.float64(223.07)]
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(150.06), np.float64(2605.15), np.float64(85.5), np.float64(2.89), np.float64(1499.91), np.float64(76.05), np.float64(2.56), np.float64(0.31), np.float64(18.91), np.float64(14.9), np.float64(1.15), np.float64(0.34), np.float64(299.74)]
amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(183.32), np.float64(2255.58), np.float64(75.58), np.float64(2.6), np.float64(1114.54), np.float64(72.84), np.float64(2.19), np.float64(0.3), np.float64(13.87), np.float64(13.33), np.float64(1.22), np.float64(0.38), np.float64(397.13)]
# amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(130.79), np.float64(3243.85), np.float64(93.59), np.float64(2.77), np.float64(1881.17), np.float64(83.78), np.float64(2.41), np.float64(0.28), np.float64(19.44), np.float64(22.63), np.float64(1.15), np.float64(0.07), np.float64(399.55)]
# amplitude, gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(109.62), np.float64(4213.89), np.float64(106.72), np.float64(2.76), np.float64(1312.16), np.float64(89.71), np.float64(2.37), np.float64(0.26), np.float64(30.16), np.float64(28.2), np.float64(1.17), np.float64(0.07), np.float64(402.44)]
amplitude=200
# gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(4853.96), np.float64(120.22), np.float64(2.75), np.float64(1585.72), np.float64(100.95), np.float64(2.38), np.float64(0.25), np.float64(43.89), np.float64(31.65), np.float64(1.17), np.float64(0.07), np.float64(2.58)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(1980.73), np.float64(78.52), np.float64(2.57), np.float64(860.81), np.float64(87.49), np.float64(2.2), np.float64(0.28), np.float64(8.97), np.float64(23.18), np.float64(1.23), np.float64(0.23), np.float64(453.7)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [np.float64(1544.5), np.float64(76.56), np.float64(2.55), np.float64(950.16), np.float64(97.42), np.float64(2.23), np.float64(0.29), np.float64(5.71), np.float64(32.01), np.float64(1.24), np.float64(0.19), np.float64(358.8)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(2097.37), np.float64(85.84), np.float64(2.96), np.float64(897.67), np.float64(104.4), np.float64(2.02), np.float64(0.25), np.float64(0.48), np.float64(41.65), np.float64(0.52), np.float64(1.18), np.float64(0.21), np.float64(254.33)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(2100.48), np.float64(89.98), np.float64(3.0), np.float64(1231.58), np.float64(111.39), np.float64(2.15), np.float64(0.27), np.float64(0.39), np.float64(51.42), np.float64(0.52), np.float64(1.19), np.float64(0.26), np.float64(221.55)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(1974.99), np.float64(79.38), np.float64(3.15), np.float64(1478.38), np.float64(86.35), np.float64(2.17), np.float64(0.31), np.float64(0.29), np.float64(66.59), np.float64(0.49), np.float64(1.14), np.float64(0.35), np.float64(212.81)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(2189.24), np.float64(74.88), np.float64(3.06), np.float64(1359.18), np.float64(74.79), np.float64(2.14), np.float64(0.3), np.float64(0.37), np.float64(39.2), np.float64(0.48), np.float64(1.14), np.float64(0.52), np.float64(251.64)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(2376.77), np.float64(74.49), np.float64(3.18), np.float64(1115.11), np.float64(67.88), np.float64(2.15), np.float64(0.31), np.float64(0.19), np.float64(60.77), np.float64(0.44), np.float64(1.14), np.float64(0.86), np.float64(216.76)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(2105.58), np.float64(69.47), np.float64(3.77), np.float64(906.78), np.float64(53.18), np.float64(2.16), np.float64(0.4), np.float64(0.18), np.float64(52.48), np.float64(0.41), np.float64(1.03), np.float64(0.9), np.float64(312.73)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(3229.64), np.float64(75.8), np.float64(2.95), np.float64(826.2), np.float64(66.09), np.float64(1.97), np.float64(0.28), np.float64(0.14), np.float64(60.06), np.float64(0.4), np.float64(1.19), np.float64(1.45), np.float64(341.99)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(3108.29), np.float64(75.05), np.float64(2.93), np.float64(1344.53), np.float64(65.32), np.float64(2.05), np.float64(0.3), np.float64(0.11), np.float64(81.98), np.float64(0.41), np.float64(1.22), np.float64(1.35), np.float64(394.92)]
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= [np.float64(3037.33), np.float64(75.17), np.float64(2.92), np.float64(1169.27), np.float64(66.49), np.float64(1.96), np.float64(0.31), np.float64(0.16), np.float64(64.49), np.float64(0.42), np.float64(1.25), np.float64(1.32), np.float64(412.49)]


a = 1+0.5* (np.random.uniform(0, 1, 14)-0.5)
gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D= gmax_AMPA*a[0], gmax_NMDA*a[1], tau_glU*a[2], tau_diff*a[3], beta*a[4], glU0*a[5], EAAT_perif*a[6], tau_F*a[7], H_F*a[8], F0*a[9], l*a[10], H_D*a[11], tau_D*a[12]


# Cell0, Cell4, Cell12, Cell9 = [1(CC-VC), 2(AMPA), 3(NMDA), 4(NMDA-TBOA)]

def MAIN_PROBLEM(IfDraw, params):
    gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D = params

    def WriteToFiles():
        # Writing **********************************************************************************************************
        aaa = open('Fig21_glU.dat', 'w')
        for i in range(len(t)):
            #                                                                  1     2                  3                 4                 5
            aaa.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], glU_NMDA_min40[i], glU_NMDA_TBOA[i], glU_AMPA_TBOA[i], glU[i]))
        aaa.close()

        bbb = open('Fig22_glU_perif.dat', 'w')
        for i in range(len(t)):
            #                                                                          1     2             3                    4                   5                       6
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], glU_perif[i], glU_perif_plus40[i], glU_perif_min40[i], glU_perif_NMDA_TBOA[i], glU_perif_AMPA_TBOA[i]))
        bbb.close()

        bbb = open('Fig23_mAMPA.dat', 'w')
        for i in range(len(t)):
            #                                                  1     2                   3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], gmax_AMPA*mAMPA[i], gmax_AMPA*mAMPA_TBOA[i]))
        bbb.close()

        bbb = open('Fig24_mNMDA.dat', 'w')
        for i in range(len(t)):
            #                                                  1     2                         3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], gmax_NMDA*mNMDA_min40[i], gmax_NMDA*mNMDA_TBOA[i]))
        bbb.close()

        bbb = open('Fig25_F.dat', 'w')
        for i in range(len(t)):
            #                                                                                                   1     2     3          4     5          6                7                8               9
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f}  \n'.format(t[i], F[i], F_TBOA[i], D[i], D_TBOA[i], F_NMDA_min40[i], D_NMDA_min40[i], F_NMDA_TBOA[i], D_NMDA_TBOA[i]))
        bbb.close()

        bbb = open('Fig27_U.dat', 'w')
        for i in range(len(t)):
            #                                                                                   1     2          3           4             5            6           7
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f}  \n'.format(t[i], U_AMPA[i], Ud_AMPA[i], Ud_plus40[i], Ud_min40[i], U_min40[i], U_plus40[i]))
        bbb.close()

        bbb = open('Fig28_Id.dat', 'w')
        for i in range(len(t)):
            #                                            1     2
            bbb.write('{:8.3f} {:8.3f}   \n'.format(t[i], Id[i]))
        bbb.close()

        # Currents in VC
        bbb = open('Fig31_I.dat', 'w')
        for i in range(len(t_Exp_CC)):
            #                                                  1            2            3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_CC[i], I_Exp_VC[i], -Id_fromExpIVC[i]))
        bbb.close()

        # Plot Voltages in CC
        bbb = open('Fig32_U.dat', 'w')
        for i in range(len(t_Exp_CC)):
            #                                                                  1            2            3                4                 5
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_CC[i], V_Exp_CC[i], U_fromExpIVC[i], Ud_fromExpIVC[i], U2_fromExpIVC[i]))
        bbb.close()

        # Plot IAMPA(t)
        bbb = open('Fig33_IAMPA.dat', 'w')
        for i in range(len(t)):
            #                                                          1     2         3              4
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], IAMPA[i], IAMPA_TBOA[i], amplitude*Stim_5(t[i], t0, duration, 20.1) ))
        bbb.close()
        bbb = open('Fig33_IexpAMPA.dat', 'w')
        for i in range(len(t_Exp_AMPA_con)):
            #                                                  1                  2                  3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_AMPA_con[i], I_Exp_AMPA_con[i], I_Exp_AMPA_TBOA[i]))
        bbb.close()

        # Plot INMDA(t)
        bbb = open('Fig34_INMDA.dat', 'w')
        for i in range(len(t)):
            #                                                  1     2               3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], INMDA_min40[i], INMDA_TBOA[i]))
        bbb.close()
        bbb = open('Fig34_IexpNMDA.dat', 'w')
        for i in range(len(t_Exp_NMDA)):
            #                                                  1              2                    3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_NMDA[i], I_Exp_NMDA_min40[i], I_Exp_NMDA_TBOA_min40[i]))
        bbb.close()

        # Plot Electrodiffusion
        bbb = open('Fig35_Electrodiff.dat', 'w')
        for i in range(len(t)):
            #                                                                  1     2                3               4                 5
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], INMDA_plus40[i], INMDA_min40[i], INMDA_plus40_[i], INMDA_min40_[i]))
        bbb.close()
        bbb = open('Fig35_ExpElectrodiff.dat', 'w')
        for i in range(len(t_Exp_NMDA)):
            #                                                  1              2                     3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_NMDA[i], I_Exp_NMDA_plus40[i], I_Exp_NMDA_min40[i]))
        bbb.close()

    def Plot_Fig2():
        fig2 = plt.figure(figsize=(10, 8))

        # Plot glU(t)
        plt.subplot(421)
        plt.plot(t, glU_NMDA_min40, 'g-', label='glU_NMDA_min40')
        plt.plot(t, glU_NMDA_TBOA, 'b-', label='glU_NMDA_TBOA')
        plt.plot(t, glU_AMPA_TBOA, 'y-', label='glU_AMPA_TBOA')
        plt.plot(t, glU, 'r-', label='glU')
        plt.title('glU')
        plt.xlabel('Time')
        plt.ylabel('glU')
        plt.grid(True)
        plt.legend()

        # Plot glU_perif(t)
        plt.subplot(422)
        plt.plot(t, glU_perif, 'y-', label='glU_perif')
        plt.plot(t, glU_perif_plus40, 'r-', label='glU_perif_plus40')
        plt.plot(t, glU_perif_min40, 'g-', label='glU_perif_min40')
        plt.plot(t, glU_perif_NMDA_TBOA, 'b-', label='glU_perif_NMDA_TBOA')
        plt.title('glU_perif')
        plt.xlabel('Time')
        plt.ylabel('glU_perif')
        plt.grid(True)
        plt.legend()

        # Plot mAMPA(t)
        plt.subplot(423)
        plt.plot(t, mAMPA, 'r-', label='mAMPA(t)')
        plt.title('mAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('mAMPA(t)')
        plt.grid(True)
        plt.legend()

        # Plot mNMDA(t)
        plt.subplot(424)
        #plt.plot(t, mNMDA, 'red', label='mNMDA(t)')
        plt.plot(t, mNMDA_min40, 'green', label='mNMDA_min40(t)')
        plt.plot(t, mNMDA_plus40, 'red',  label='mNMDA_plus40(t)')
        plt.plot(t, mNMDA_TBOA,  'blue',  label='mNMDA_TBOA(t)')
        plt.title('mNMDA(t)')
        plt.xlabel('Time, ms')
        plt.ylabel('mNMDA(t)')
        plt.grid(True)
        plt.legend()

        # Plot F(t)
        plt.subplot(425)
        plt.plot(t, F, 'red', label='F(t)')
        plt.plot(t, F_TBOA, 'orange', label='F_TBOA(t)')
        plt.plot(t, D, label='D(t)')
        plt.plot(t, D_TBOA, label='D_TBOA(t)')
        plt.title('Synaptic facilitation')
        plt.xlabel('Time, ms')
        plt.ylabel('F')
        plt.grid(True)
        plt.legend()

        # Plot U(t) from simulated gAMPA and mNMDA
        plt.subplot(427)
        if IfOneOrTwoCompartments == 2:
            plt.plot(t, U_NMDA_TBOA, label='U_NMDA_TBOA(t)')
            plt.plot(t, Ud_NMDA_TBOA, 'blue', label='Ud_NMDA_TBOA(t)')
            plt.plot(t, Ud_plus40, 'red', label='Ud_plus40(t)')
            plt.plot(t, Ud_min40, 'orange', label='Ud_min40(t)')
        plt.title('U(t) from simulated gAMPA and gNMDA')
        plt.xlabel('Time, ms')
        plt.ylabel('mV')
        plt.grid(True)
        plt.legend()

        # Plot Id(t) from simulated gAMPA and gNMDA
        plt.subplot(428)
        if IfOneOrTwoCompartments == 2:
            plt.plot(t, Id, 'blue', label='Id(t)')
        plt.title('Id(t) from simulated gAMPA and gNMDA')
        plt.xlabel('ms')
        plt.ylabel('pA')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()

    def Plot_Fig3():
        fig3 = plt.figure(figsize=(10, 12))

        # Plot Currents in VC
        plt.subplot(521)
        plt.plot(t_Exp_VC, I_Exp_VC, 'black', label='I_Exp_VC')
        plt.plot(t_Exp_CC, -Id_fromExpIVC, 'red', label='-Id_fromExpIVC')
        plt.title('Fig.3.1: Currents in VC')
        plt.xlabel('ms')
        plt.ylabel('pA')
        plt.xlim(0, 100)
        # plt.ylim(-200, 20)
        plt.grid(True)
        plt.legend()

        # Plot Voltages in CC
        plt.subplot(522)
        plt.plot(t_Exp_CC, V_Exp_CC, 'black', label='V_Exp_CC(t)')
        plt.plot(t_Exp_CC, U_fromExpIVC, 'yellow', label='U_fromExpIVC')
        plt.plot(t_Exp_CC, Ud_fromExpIVC, 'orange', label='Ud_fromExpIVC')
        plt.plot(t_Exp_CC, U2_fromExpIVC, 'red', label='U2_fromExpIVC')
        plt.title('Fig.3.2: Voltages in CC')
        plt.xlabel('ms')
        plt.ylabel('mV')
        plt.xlim(0, 100)
        # plt.ylim(None, 100)
        plt.grid(True)
        plt.legend()

        # Plot IAMPA(t)
        plt.subplot(512)
        plt.plot(t, IAMPA, 'red', label='IAMPA')
        plt.plot(t, IAMPA_TBOA, 'orange', label='IAMPA_TBOA')
        plt.plot(t_Exp_AMPA_con, I_Exp_AMPA_con, 'black', label='Exp: AMPA, con')
        plt.plot(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, 'gray', label='Exp: AMPA, TBOA')
        plt.title('Fig.3.3: IAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 200)
        plt.ylim(None, 100)

        # Plot INMDA(t)
        plt.subplot(513)
        plt.plot(t, INMDA_min40, 'red', label='INMDA_min40')
        plt.plot(t, INMDA_TBOA, 'orange', label='INMDA_TBOA')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_min40, 'black', label='Exp: NMDA,  con,-20')
        plt.plot(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40, 'gray', label='Exp: NMDA, TBOA, -20')
        plt.title('Fig.3.4: INMDA')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 1000)
        plt.ylim(-1000, 100)

        # Plot Electrodiffusion
        plt.subplot(514)
        plt.plot(t, INMDA_plus40, 'red', label='INMDA_plus40')
        plt.plot(t, INMDA_min40, 'orange', label='INMDA_min40')
        plt.plot(t, INMDA_plus40_, 'yellow', label='INMDA_plus40_')
        plt.plot(t, INMDA_min40_, 'yellow', label='INMDA_min40_')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_plus40, 'black', label='Exp: NMDA, +40')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_min40, 'gray', label='Exp: NMDA, -20')
        plt.title('Fig.3.5: Electrodiffusion')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend(loc='lower right')
        plt.xlim(0, 1000)
        plt.ylim(-800, 2200)

        # Plot Normalized curves
        plt.subplot(515)
        I_Exp_NMDA_plus40_norm = np.array(I_Exp_NMDA_plus40) / 600
        I_Exp_NMDA_min40_norm = np.array(I_Exp_NMDA_min40) / (-500)
        plt.plot(t, INMDA_plus40 / np.max(INMDA_plus40), 'red', label='INMDA_plus40')
        plt.plot(t, INMDA_min40 / np.min(INMDA_min40), 'orange', label='INMDA_min40')
        # plt.plot(t, INMDA_plus40_/np.max(np.abs(INMDA_plus40_)), 'yellow', label='INMDA_plus40_')
        # plt.plot(t, INMDA_min40_/np.max(np.abs(INMDA_min40_)),  'yellow', label='INMDA_min40_')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_plus40_norm, 'black', label='Exp: NMDA, +40')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_min40_norm, 'gray', label='Exp: NMDA, -20')
        plt.title('Fig.3.6: normalized curves')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend(loc='lower right')
        plt.xlim(0, 1000)
        plt.ylim(0, 1.1)

        plt.tight_layout()

    # Time points
    t = np.linspace(0, t_end, Nt_end)
    ZZZ = 0*t


    # Solve the ODE system for AMPA in control                  2019-07-05_001Group1Series18.abf (Cell 4)
    pars_ = [beta, tau_glU, tau_diff, glU0*0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU = sol[:, 0]
    glU_perif = sol[:, 1]
    F = sol[:, 2]
    D = sol[:, 3]
    mAMPA = sol[:,4] #S_AMPA(glU)
    mNMDA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for AMPA in TBOA                     2019-07-05_001Group1Series21.abf (Cell 4)
    pars_ = [beta, tau_glU, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU_AMPA_TBOA = sol[:, 0]
    glU_perif_AMPA_TBOA = sol[:, 1]
    F_TBOA = sol[:, 2]
    D_TBOA = sol[:, 3]
    mAMPA_TBOA = sol[:,4] #S_AMPA(sol[:, 0])
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0]) - S_NMDA_scalar(glU0)

    # Solve the ODE system for NMDA in TBOA                     Data_sent_in_April2024\NMDA Polarity\TBOA\Pyr09\2019-12-18_001Group1Series19.atf
    pars_ = [beta, tau_glU, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_NMDA_TBOA = sol[:, 0]
    glU_perif_NMDA_TBOA = sol[:, 1]
    F_NMDA_TBOA = sol[:, 2]
    D_NMDA_TBOA = sol[:, 3]
    mNMDA_TBOA = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0]) - S_NMDA_scalar(glU0)

    # Solve the ODE system for NMDA for +40                     Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
    pars_ = [beta, tau_glU, tau_diff, glU0*0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_perif_plus40 = sol[:, 1]
    mNMDA_plus40 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for NMDA for -20                     Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
    pars_ = [beta, tau_glU, tau_diff, glU0*0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_perif_min40 = sol[:, 1]
    glU_NMDA_min40 = sol[:, 0]
    F_NMDA_min40 = sol[:, 2]
    D_NMDA_min40 = sol[:, 3]
    mNMDA_min40 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])


    # Membrane potential, VC-mode
    IAMPA, U         = OneCompartment_VC(t, gmax_AMPA * mAMPA,      gmax_NMDA*mNMDA_min80,      Cell4.Vh,  Mg)
    IAMPA_TBOA, U    = OneCompartment_VC(t, gmax_AMPA * mAMPA_TBOA, gmax_NMDA*mNMDA_TBOA_min80, Cell4.Vh,  Mg)
    INMDA_TBOA, U    = OneCompartment_VC(t, ZZZ,                    gmax_NMDA*mNMDA_TBOA,       Cell9.Vh, Mg)
    INMDA_plus40_, U = OneCompartment_VC(t, ZZZ,                    gmax_NMDA*mNMDA_plus40,     Cell12.Vh2, Mg)
    INMDA_min40_, U  = OneCompartment_VC(t, ZZZ,                    gmax_NMDA*mNMDA_min40,      Cell12.Vh,Mg)

    if IfOneOrTwoCompartments == 2:
        IAMPA,        U_AMPA,      Ud_AMPA,      Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA,        gmax_NMDA*mNMDA_min80,      Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3
        IAMPA_TBOA,   U_AMPA_TBOA, Ud_AMPA_TBOA, Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA_TBOA,   gmax_NMDA*mNMDA_TBOA_min80, Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3
        INMDA_TBOA,   U_NMDA_TBOA, Ud_NMDA_TBOA, Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA * mNMDA_TBOA,     Cell9.Vh,   tau_m, Cell9.Gs,  Cell9.VL,  l, gamma, Mg, Vrev)        #Fig.3.4
        INMDA_plus40, U_plus40,    Ud_plus40,    Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA * mNMDA_plus40,  Cell12.Vh2, tau_m, Cell12.Gs, Cell12.VL, l, gamma, Mg, Vrev) #Fig.3.5
        INMDA_min40,  U_min40,     Ud_min40,     Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA * mNMDA_min40,   Cell12.Vh,  tau_m, Cell12.Gs, Cell12.VL, l, gamma, Mg, Vrev) #Fig.3.5

    # Data-dependent simulations *******************************************************************************************
    # Membrane potential, CC-mode
    U_fromExpIVC                                = OneCompartment_CC__given_IVC(t_Exp_VC, -I_Exp_VC, Cell0.Vh, tau_m, Cell0.Gs, Cell0.VL)
    U2_fromExpIVC, Ud_fromExpIVC, Id_fromExpIVC = TwoCompartments_CC_given_IVC(t_Exp_VC, -I_Exp_VC, Cell0.Vh, tau_m, Cell0.Gs, Cell0.VL, l, gamma)

    if IfDraw:
        Plot_Fig2()
        Plot_Fig3()
        plt.pause(0.1)
        # plt.show()
        WriteToFiles()

    Functional = Residual(t_Exp_AMPA_con,  I_Exp_AMPA_con,          t, IAMPA,                   150) + \
                 Residual(t_Exp_AMPA_con,  I_Exp_AMPA_con,          t, IAMPA,                    35) + \
                 Residual(t_Exp_AMPA_con,  I_Exp_AMPA_con,          t, IAMPA,                    60)*2 + \
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,              150) + \
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,               35) + \
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,               60)*2 + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_plus40,       t, INMDA_plus40,            500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             100) + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              100) * 4 + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             100) * 4

    return Functional

def CC_VC_fitting(IfDraw, params):
    tau_m, gamma, l = params

    t = t_Exp_VC # time discretization in the model is from VC
    #***************************************************************************************************************************
    U2_fromExpIVC, Ud_fromExpIVC, Id_fromExpIVC = TwoCompartments_CC_given_IVC(t, -I_Exp_VC, Cell0.Vh,tau_m,Cell0.Gs,Cell0.VL,l,gamma)      #Sergey: Gs=1/100 MOhm   #Vh=-87, VL=-63
    #***************************************************************************************************************************

    # Plotting
    if IfDraw:
        plt.figure(figsize=(10, 4))
        # Plot Currents in VC
        plt.subplot(121)
        plt.plot(t_Exp_VC, I_Exp_VC, 'black', label='I_Exp_VC(t)')
        plt.plot(t_Exp_CC, -Id_fromExpIVC, 'red', label='-Id_fromExpIVC(t)')
        plt.title('Currents in VC')
        plt.xlabel('ms')
        plt.ylabel('pA')
        plt.xlim(0, 100)
        # plt.ylim(-200, 20)
        plt.grid(True)
        plt.legend()
        # Plot Voltages in CC
        plt.subplot(122)
        plt.plot(t_Exp_CC, V_Exp_CC, 'black', label='V_Exp_CC(t)')
        plt.plot(t, U2_fromExpIVC, 'red', label='U2_fromExpIVC(t)')
        plt.plot(t, Ud_fromExpIVC, 'blue', label='Ud_fromExpIVC(t)')
        plt.title('Voltages in CC')
        plt.xlabel('ms')
        plt.ylabel('mV')
        plt.xlim(0, 100)
        # plt.ylim(None, 100)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.pause(0.1)

    # Result of fitting
    Functional = Residual(t_Exp_CC, V_Exp_CC,               t, U2_fromExpIVC,    80)
    return Functional

def AMPA_fitting(IfDraw, params):
    amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU, EAAT_perif, beta = params
    # Time points
    t = np.linspace(0, t_end, Nt_end)
    ZZZ = 0*t

    # Solve the ODE system for AMPA in control                  2019-07-05_001Group1Series18.abf (Cell 4)
    pars_ = [beta, tau_glU, tau_diff, glU0*0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU = sol[:, 0]
    glU_perif = sol[:, 1]
    F = sol[:, 2]
    D = sol[:, 3]
    mAMPA = sol[:,4] #S_AMPA(glU)
    mNMDA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for AMPA in TBOA                     2019-07-05_001Group1Series21.abf (Cell 4)
    pars_ = [beta, tau_glU, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU_AMPA_TBOA = sol[:, 0]
    glU_perif_AMPA_TBOA = sol[:, 1]
    F_TBOA = sol[:, 2]
    D_TBOA = sol[:, 3]
    mAMPA_TBOA = sol[:,4] #S_AMPA(sol[:, 0])
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0]) - S_NMDA_scalar(glU0)

    # Membrane potential, VC-mode
    IAMPA,        U_AMPA,      Ud_AMPA,      Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA,        gmax_NMDA*mNMDA_min80,      Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3
    IAMPA_TBOA,   U_AMPA_TBOA, Ud_AMPA_TBOA, Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA_TBOA,   gmax_NMDA*mNMDA_TBOA_min80, Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3

    # Plotting
    if IfDraw:
        plt.figure(figsize=(8, 12))

        # Plot IAMPA(t)
        plt.subplot(611)
        plt.plot(t, IAMPA, 'r-', label='IAMPA(t)')
        plt.plot(t, IAMPA_TBOA, 'orange', label='IAMPA_TBOA(t)')
        #plt.plot(t, -Id, label='-Id(t)')
        plt.plot(t_Exp_AMPA_con, I_Exp_AMPA_con, 'black', label='Exp: AMPA, con')
        plt.plot(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, 'gray', label='Exp: AMPA, TBOA')
        plt.title('Fig.3.3: IAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 200)
        plt.ylim(None, 100)

        # Plot F(t)
        plt.subplot(612)
        plt.plot(t, F, 'blue', label='F(t)')
        plt.plot(t, F_TBOA, 'orange', label='F_TBOA(t)')
        plt.plot(t, D, 'red', label='D(t)')
        plt.plot(t, D_TBOA, 'green', label='D_TBOA(t)')
        plt.title('Fig.2.5: Synaptic facilitation')
        plt.xlabel('ms')
        plt.ylabel('F(t)')
        plt.grid(True)
        plt.xlim(0, 200)
        plt.legend()

        # Plot glU(t)
        plt.subplot(613)
        plt.plot(t, glU, 'b-', label='glU(t)')
        plt.plot(t, glU_AMPA_TBOA, 'orange', label='glU_AMPA_TBOA')
        plt.plot(t, glU_perif, 'yellow', label='glU_perif')
        plt.plot(t, glU_perif_AMPA_TBOA, 'gray', label='glU_perif_AMPA_TBOA')
        plt.title('Fig.2.1: glU(t)')
        plt.xlabel('Time')
        plt.ylabel('glU(t)')
        plt.grid(True)
        plt.xlim(0, 200)
        plt.legend()

        # Plot glU_perif(t)
        plt.subplot(614)
        plt.plot(t, glU_perif, 'yellow', label='glU_perif')
        plt.plot(t, glU_perif_AMPA_TBOA, 'gray', label='glU_perif_AMPA_TBOA')
        plt.title('glU_perif(t)')
        plt.xlabel('Time')
        plt.ylabel('glU_perif(t)')
        plt.grid(True)
        plt.xlim(0, 200)
        plt.legend()

        # Plot mAMPA(t)
        plt.subplot(615)
        plt.plot(t, mAMPA, 'r-', label='mAMPA(t)')
        plt.title('Fig.2.3: mAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('mAMPA(t)')
        plt.xlim(0, 200)
        plt.grid(True)
        plt.legend()

        # Plot Ud(t)
        plt.subplot(616)
        plt.plot(t, Ud_AMPA, 'r-', label='Ud_AMPA(t)')
        plt.title('Ud(t)')
        plt.xlabel('Time')
        plt.ylabel('Ud(t)')
        plt.xlim(0, 200)
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.pause(0.1)

    # Result of fitting
    Functional = Residual(t_Exp_AMPA_con,  I_Exp_AMPA_con,  t, IAMPA,                   150) + \
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, t, IAMPA_TBOA,              150)
    return Functional

def TBOA_fitting(IfDraw, params):
    gmax_NMDA, beta, tau_diff, glU0, EAAT_perif = params
    # Time points
    t = np.linspace(0, t_end, Nt_end)
    ZZZ = 0*t

    # Solve the ODE system for NMDA for -20                     Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
    pars_ = [beta, tau_glU, tau_diff, glU0*0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    mNMDA_min40 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for AMPA in TBOA
    pars_ = [beta, tau_glU, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    mAMPA_TBOA = sol[:,4] #S_AMPA(glU)
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0]) - S_NMDA_scalar(glU0)

    # Solve the ODE system for NMDA in TBOA
    pars_ = [beta, tau_glU, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    mNMDA_TBOA       = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0]) - S_NMDA_scalar(glU0)

    # Membrane potential, VC-mode
    IAMPA_TBOA,  U, Ud, Id = TwoCompartments_VC(t, gmax_AMPA * mAMPA_TBOA, gmax_NMDA*mNMDA_TBOA_min80, Cell4.Vh,  tau_m, Cell4.Gs, Cell4.VL, l, gamma, Mg, Vrev)  # Fig.3.3
    INMDA_TBOA,  U, Ud, Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA*mNMDA_TBOA,       Cell9.Vh,  tau_m, Cell9.Gs, Cell9.VL, l, gamma, Mg, Vrev)  # Fig.3.4
    INMDA_min40, U, Ud, Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA*mNMDA_min40,      Cell12.Vh, tau_m, Cell12.Gs, Cell12.VL, l, gamma, Mg, Vrev)  # Fig.3.5

    # Plotting
    if IfDraw:
        plt.figure(figsize=(8, 6))

        # Plot IAMPA(t)
        plt.subplot(211)
        plt.plot(t, IAMPA_TBOA, 'orange', label='IAMPA_TBOA(t)')
        plt.plot(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, 'gray', label='Exp: AMPA, TBOA')
        plt.title('Fig.3: IAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 200)
        plt.ylim(None, 100)

        # Plot INMDA(t)
        plt.subplot(212)
        plt.plot(t, INMDA_TBOA, 'orange', label='INMDA_TBOA(t)')
        plt.plot(t, INMDA_min40, 'red', label='INMDA_min40(t)')
        plt.plot(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40, 'gray', label='Exp: NMDA, TBOA')
        plt.plot(t_Exp_NMDA, I_Exp_NMDA_min40, 'black', label='Exp: NMDA, min40')
        plt.title('Fig.4: INMDA(t)')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 1000)
        plt.ylim(None, 100)

        plt.tight_layout()
        plt.pause(0.1)

    # Result of fitting
    Functional = Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,              200)*0.2 + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              800) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             400) + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              100)*4 + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             100)*4
    return Functional

def objective_function(params):
    #        ************
    result = MAIN_PROBLEM(IfDraw, params)
    #        ************
    print(round(result,4), ': gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D=', [round(param, 2) for param in params])
    return result

def objective_function2(params):
    #        *************
    result = CC_VC_fitting(IfDraw, params)
    #        *************
    print(round(result,4), ': tau_m, gamma, l=', [round(param, 2) for param in params])
    return result

def objective_function3(params):
    #        ************
    result = AMPA_fitting(IfDraw, params)
    #        ************
    print(round(result,4), ': gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU, EAAT_perif, beta=', [round(param, 2) for param in params])
    return result

def objective_function4(params):
    #        ************
    result = TBOA_fitting(IfDraw, params)
    #        ************
    print(round(result,4), ': gmax_NMDA, beta, tau_diff, glU0, EAAT_perif=', [round(param, 2) for param in params])
    return result

def save_history(params):
    with open('parameter_history.txt', 'a') as file:
        file.write(', '.join(map(str, [round(param, 2) for param in params])) + '\n')


# Optimization *********************************************************************************************************
# Optimization *********************************************************************************************************
IfDraw=False


# # CC_VC **********************************************************************************************
# CC_VC_fitting(True, params=[tau_m, gamma, l])
# func = objective_function2
# initial_guess = [tau_m, gamma, l]
# bounds = [(3, 100), (0.1, 10), (0.05, 4)]
# # Perform optimization *******************************************************************************
# result = minimize(func, initial_guess, bounds=bounds, callback=save_history, options={'maxiter': 20})
# # ****************************************************************************************************

# # AMPA_fitting ***************************************************************************************
# AMPA_fitting(True, params=[amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU, EAAT_perif, beta])
# func = objective_function3
# initial_guess            =[amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU, EAAT_perif, beta]
# # Perform optimization *******************************************************************************
# result = minimize(objective_function3, initial_guess, callback=save_history, options={'maxiter': 100}, method='Nelder-Mead')
# # ****************************************************************************************************

# # TBOA_fitting ***************************************************************************************
# TBOA_fitting(True, params=[gmax_NMDA, beta, tau_diff, glU0, EAAT_perif])
# func = objective_function4
# initial_guess = [gmax_NMDA, beta, tau_diff, glU0, EAAT_perif]
# # Perform optimization *******************************************************************************
# result = minimize(objective_function4, initial_guess, callback=save_history, options={'maxiter': 100}, method='Nelder-Mead')
# # ****************************************************************************************************

# MAIN *************************************************************************************************
MAIN_PROBLEM(True, params=[gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D])
# ******************************************************************************************************
func = objective_function
initial_guess = [gmax_AMPA, gmax_NMDA, tau_glU, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, F0, l, H_D, tau_D]
result = minimize(objective_function, initial_guess, callback=save_history, options={'maxiter': 500}, method='Nelder-Mead')
# ****************************************************************************************************

params = result.x
minimized_error = result.fun
print("Optimized Parameters:", params)
print("Minimized Error:", minimized_error)
IfDraw=True
func(params)
plt.savefig('Fit.png', dpi=300)

plt.show()
