import numpy as np
import pickle
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from Pars_and_Functions10_numba import Stim_5,S_AMPA,S_NMDA,fEAAT2,fNMDA,Filter_Array,f_tau_diff,Residual,Interpolate_for_t,LoadExpData,sigmoid,half_sigmoid, System_of_ODEs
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
        Id[i] = -gAMPA[i]                             * (U[i] - Vrev) \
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

# # Define the system of differential equations
# def System_of_ODEs(y, t, Stim, t0, duration, amplitude, ISI, params):
#     beta, tau_glU, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D = params
#     glU, glU_perif, F, D, mAMPA = y
#
#     nu_ = amplitude*Stim(t, t0, duration, ISI)
#     F_ = F
#     #F_ = F*half_sigmoid(100 * glU_perif) #half_sigmoid(F0 + H_F * glU_perif)
#     #dF_dt = -(F-F_)/1
#     #D = 1
#     #*******************************************************************************************************************
#     dglU_dt       = (glU_perif - glU) / tau_glU          + F_*nu_#*D       #- EAAT      *fEAAT2(glU,      Na_e,Na_a)
#
#     dglU_perif_dt = (glU - glU_perif) / (tau_glU * beta) + (glU0 - glU_perif) / tau_diff - EAAT_perif*fEAAT2(glU_perif)
#
#     dF_dt = -(F-F0)/tau_F + H_F * (1-F) * glU_perif/28#muM
#
#     dD_dt = -(D- 1)/tau_D - H_D *  D    * S_AMPA(glU)
#
#     dmAMPA_dt = (- mAMPA + S_AMPA(glU) * D )/tau_AMPA
#     #*******************************************************************************************************************
#     return [dglU_dt, dglU_perif_dt, dF_dt, dD_dt, dmAMPA_dt]

def InitialConditions(params):
    # Initial conditions of the System of ODEs, assuming small glU and glU_perif for fEAAT2
    beta, tau_glU, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D = params
    t = np.linspace(0, 1000, 1000)
    y0 = [0,0,F0,1,0]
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
tau_glU0 = 2 #8#13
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
gmax2_NMDA =105 #450  #nS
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
# amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [66.44, 13553.21, 57.4, 99.21, 2.58, 1169.69, 2152.04, 73.54, 0.0, 0.19, 13.28, 127.65, 1.22]
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [33.02, 30239.12, 13.38, 2834.28, 0.28, 0.05, 258.05, 2.77, 0.27, 57.63, 0.01]
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [34.79, 23531.73, 16.86, 2863.09, 0.35, 0.06, 122.84, 3.43, 0.32, 65.03, 0.01]
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [33.69, 23850.91, 10.79, 2468.87, 0.42, 0.09, 107.26, 3.85, 0.45, 71.81, 0.02]
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [34.67, 24049.69, 8.78, 2874.71, 0.48, 0.08, 105.76, 3.51, 0.57, 59.97, 0.02]
amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [34.27, 24114.28, 8.22, 2781.92, 0.53, 0.08, 98.53, 3.59, 1.13, 57.17, 0.02]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [34.2, 31016.61, 76.79, 146.5, 2.87, 2126.65, 2811.13, 67.29, 0.01, 0.22, 1946.81, 14.43, 1.12]
#amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0= [33.77, 24274.42, 10.97, 1783.94, 0.54, 0.07, 101.69, 3.63, 1.86, 59.09, 0.02]
# H_F, tau_F, F0, H_D, tau_D, tau_glU0= [10.97, 1783.94, 0.54, 0.07, 101.69, 3.63]
F0, H_D, tau_D, tau_glU0= [0.54, 2.8, 100.0, 3.3]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [40.69, 22720.04, 59.84, 114.93, 2.98, 2216.72, 3401.67, 54.54, 0.01, 0.27, 1856.16, 16.42, 1.11]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [39.53, 19834.55, 81.82, 158.22, 3.34, 1920.43, 3166.19, 83.82, 0.01, 0.22, 2514.44, 9.64, 1.04]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [41.91, 19615.01, 63.68, 120.22, 3.11, 1949.68, 1238.35, 60.56, 0.02, 0.22, 3028.36, 5.42, 1.08]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l=[68.27, 11046.02, 85.93, 147.1, 2.81, 1517.68, 538.84, 95.76, 0.02, 0.24, 2941.56, 5.56, 1.26]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, dV_tau_glU, beta, glU0, EAAT_perif, tau_F, H_F,l= [93.57, 5502.73, 92.84, 164.98, 3.07, 1506.39, 505.46, 166.3, 0.02, 0.23, 835.9, 9.13, 1.2]
amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D= [98.95, 6221.59, 85.15, 155.15, 3.08, 3167.49, 153.68, 0.06, 0.24, 292.64, 6.05, 1.27, 1.9, 455.71]
# beta=beta
# tau_glU0=tau_glU0*5
# amplitude=amplitude/2
# duration=duration*2
# beta=beta/2
# tau_glu0=tau_glU0*2
# Cell0, Cell4, Cell12, Cell9 = [1(CC-VC), 2(AMPA), 3(NMDA), 4(NMDA-TBOA)]

def MAIN_PROBLEM(IfDraw, params):
    amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D = params

    def WriteToFiles():
        # Writing **********************************************************************************************************
        aaa = open('Fig21_glU.dat', 'w')
        for i in range(len(t)):
            #                                                             1     2                  3                 4                 5
            aaa.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], glU_NMDA_min40[i], glU_NMDA_TBOA[i], glU_AMPA_TBOA[i], glU[i]))
        aaa.close()

        bbb = open('Fig22_glU_perif.dat', 'w')
        for i in range(len(t)):
            #                                                                     1     2             3                    4                   5                       6
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], glU_perif[i], glU_perif_plus40[i], glU_perif_min40[i], glU_perif_NMDA_TBOA[i], glU_perif_AMPA_TBOA[i]))
        bbb.close()

        bbb = open('Fig23_mAMPA.dat', 'w')
        for i in range(len(t)):
            #                                             1     2                   3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], gmax_AMPA*mAMPA[i], gmax_AMPA*mAMPA_TBOA[i]))
        bbb.close()

        bbb = open('Fig24_mNMDA.dat', 'w')
        for i in range(len(t)):
            #                                             1     2                          3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], gmax2_NMDA*mNMDA_min40[i], gmax_NMDA*mNMDA_TBOA[i]))
        bbb.close()

        bbb = open('Fig25_F.dat', 'w')
        for i in range(len(t)):
            #                                                                                              1     2     3          4     5          6                7                8               9
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f}  \n'.format(t[i], F[i], F_TBOA[i], D[i], D_TBOA[i], F_NMDA_min40[i], D_NMDA_min40[i], F_NMDA_TBOA[i], D_NMDA_TBOA[i]))
        bbb.close()

        bbb = open('Fig27_U.dat', 'w')
        for i in range(len(t)):
            #                                                                              1     2          3           4             5            6           7
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f}  \n'.format(t[i], U_AMPA[i], Ud_AMPA[i], Ud_plus40[i], Ud_min40[i], U_min40[i], U_plus40[i]))
        bbb.close()

        bbb = open('Fig28_Id.dat', 'w')
        for i in range(len(t)):
            #                                       1     2
            bbb.write('{:8.3f} {:8.3f}   \n'.format(t[i], Id[i]))
        bbb.close()

        # Currents in VC
        bbb = open('Fig31_I.dat', 'w')
        for i in range(len(t_Exp_CC)):
            #                                             1            2            3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_CC[i], I_Exp_VC[i], -Id_fromExpIVC[i]))
        bbb.close()

        # Plot Voltages in CC
        bbb = open('Fig32_U.dat', 'w')
        for i in range(len(t_Exp_CC)):
            #                                                             1            2            3                4                 5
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
            #                                             1                  2                  3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_AMPA_con[i], I_Exp_AMPA_con[i], I_Exp_AMPA_TBOA[i]))
        bbb.close()

        # Plot INMDA(t)
        bbb = open('Fig34_INMDA.dat', 'w')
        for i in range(len(t)):
            #                                             1     2               3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], INMDA_min40[i], INMDA_TBOA[i]))
        bbb.close()
        bbb = open('Fig34_IexpNMDA.dat', 'w')
        for i in range(len(t_Exp_NMDA)):
            #                                             1              2                    3
            bbb.write('{:8.3f} {:8.3f} {:8.3f} \n'.format(t_Exp_NMDA[i], I_Exp_NMDA_min40[i], I_Exp_NMDA_TBOA_min40[i]))
        bbb.close()

        # Plot Electrodiffusion
        bbb = open('Fig35_Electrodiff.dat', 'w')
        for i in range(len(t)):
            #                                                             1     2                3               4                 5
            bbb.write('{:8.3f} {:8.3f} {:8.3f} {:8.3f} {:8.3f} \n'.format(t[i], INMDA_plus40[i], INMDA_min40[i], INMDA_plus40_[i], INMDA_min40_[i]))
        bbb.close()
        bbb = open('Fig35_ExpElectrodiff.dat', 'w')
        for i in range(len(t_Exp_NMDA)):
            #                                             1              2                     3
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
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU = sol[:, 0]
    glU_perif = sol[:, 1]
    F = sol[:, 2]
    D = sol[:, 3]
    mAMPA = sol[:,4] #S_AMPA(glU)
    mNMDA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for AMPA in TBOA                     2019-07-05_001Group1Series21.abf (Cell 4)
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU_AMPA_TBOA = sol[:, 0]
    glU_perif_AMPA_TBOA = sol[:, 1]
    F_TBOA = sol[:, 2]
    D_TBOA = sol[:, 3]
    mAMPA_TBOA = sol[:,4] #S_AMPA(sol[:, 0])
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for NMDA in TBOA                     Data_sent_in_April2024\NMDA Polarity\TBOA\Pyr09\2019-12-18_001Group1Series19.atf
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_NMDA_TBOA = sol[:, 0]
    glU_perif_NMDA_TBOA = sol[:, 1]
    F_NMDA_TBOA = sol[:, 2]
    D_NMDA_TBOA = sol[:, 3]
    mNMDA_TBOA = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for NMDA for +40                     Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_perif_plus40 = sol[:, 1]
    mNMDA_plus40 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for NMDA for -20                     Data_sent_in_April2024\NMDA Polarity\Control\Pyr12\2020-08-31_001Group1Series03-12.atf
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    glU_perif_min40 = sol[:, 1]
    glU_NMDA_min40 = sol[:, 0]
    F_NMDA_min40 = sol[:, 2]
    D_NMDA_min40 = sol[:, 3]
    mNMDA_min40 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])


    # Membrane potential, VC-mode
    IAMPA, U         = OneCompartment_VC(t, gmax_AMPA * mAMPA,      gmax_NMDA*mNMDA_min80,       Cell4.Vh,  Mg)
    IAMPA_TBOA, U    = OneCompartment_VC(t, gmax_AMPA * mAMPA_TBOA, gmax_NMDA*mNMDA_TBOA_min80,  Cell4.Vh,  Mg)
    INMDA_TBOA, U    = OneCompartment_VC(t, ZZZ,                    gmax_NMDA * mNMDA_TBOA,      Cell9.Vh, Mg)
    INMDA_plus40_, U = OneCompartment_VC(t, ZZZ,                    gmax2_NMDA * mNMDA_plus40,   Cell12.Vh2, Mg)
    INMDA_min40_, U  = OneCompartment_VC(t, ZZZ,                    gmax2_NMDA * mNMDA_min40,    Cell12.Vh,Mg)

    if IfOneOrTwoCompartments == 2:
        IAMPA,        U_AMPA,      Ud_AMPA,      Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA,        gmax_NMDA*mNMDA_min80,      Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3
        IAMPA_TBOA,   U_AMPA_TBOA, Ud_AMPA_TBOA, Id = TwoCompartments_VC(t, gmax_AMPA*mAMPA_TBOA,   gmax_NMDA*mNMDA_TBOA_min80, Cell4.Vh,   tau_m, Cell4.Gs,  Cell4.VL,  l, gamma, Mg, Vrev)        #Fig.3.3
        INMDA_TBOA,   U_NMDA_TBOA, Ud_NMDA_TBOA, Id = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA * mNMDA_TBOA,     Cell9.Vh,   tau_m, Cell9.Gs,  Cell9.VL,  l, gamma, Mg, Vrev)        #Fig.3.4
        INMDA_plus40, U_plus40,    Ud_plus40,    Id = TwoCompartments_VC(t, ZZZ,                    gmax2_NMDA * mNMDA_plus40,  Cell12.Vh2, tau_m, Cell12.Gs, Cell12.VL, l, gamma, Mg, Vrev) #Fig.3.5
        INMDA_min40,  U_min40,     Ud_min40,     Id = TwoCompartments_VC(t, ZZZ,                    gmax2_NMDA * mNMDA_min40,   Cell12.Vh,  tau_m, Cell12.Gs, Cell12.VL, l, gamma, Mg, Vrev) #Fig.3.5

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
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,              150) + \
                 Residual(t_Exp_AMPA_con,  I_Exp_AMPA_con,          t, IAMPA,                    35) + \
                 Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,               35) + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_plus40,       t, INMDA_plus40,            500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             500) + \
                 Residual(t_Exp_NMDA,      I_Exp_NMDA_min40,        t, INMDA_min40,             100)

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
    amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0 = params
    # Time points
    t = np.linspace(0, t_end, Nt_end)
    ZZZ = 0*t

    # Solve the ODE system for AMPA in control                  2019-07-05_001Group1Series18.abf (Cell 4)
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU = sol[:, 0]
    glU_perif = sol[:, 1]
    F = sol[:, 2]
    D = sol[:, 3]
    mAMPA = sol[:,4] #S_AMPA(glU)
    mNMDA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for AMPA in TBOA                     2019-07-05_001Group1Series21.abf (Cell 4)
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    glU_AMPA_TBOA = sol[:, 0]
    glU_perif_AMPA_TBOA = sol[:, 1]
    F_TBOA = sol[:, 2]
    D_TBOA = sol[:, 3]
    mAMPA_TBOA = sol[:,4] #S_AMPA(sol[:, 0])
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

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
    gmax_NMDA, beta, tau_glU0 = params
    # Time points
    t = np.linspace(0, t_end, Nt_end)
    ZZZ = 0*t

    # Solve the ODE system for AMPA in TBOA
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 20.1, pars_), hmax=dt_max_ode)
    mAMPA_TBOA = sol[:,3] #S_AMPA(sol[:, 0])
    mNMDA_TBOA_min80 = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Solve the ODE system for NMDA in TBOA
    pars_ = [beta, tau_glU0, tau_diff, glU0, EAAT_perif*0, tau_F, H_F, F0, tau_AMPA, H_D, tau_D]
    y0 = InitialConditions(pars_)  # Initial values for glu, glU_perif, and F, respectively
    sol = odeint(System_of_ODEs, y0, t, args=(Stim_5, t0, duration, amplitude, 10.1, pars_), hmax=dt_max_ode)
    mNMDA_TBOA = NMDA_07*S_NMDA(sol[:, 1]) + (1-NMDA_07)*S_NMDA(sol[:, 0])

    # Membrane potential, VC-mode
    IAMPA_TBOA, U, Ud, IVC, Id, Id_from_IVC = TwoCompartments_VC(t, gmax_AMPA * mAMPA_TBOA, gmax2_NMDA*mNMDA_TBOA_min80, Cell4.Vh, tau_m, Cell4.Gs, Cell4.VL, l, gamma, Mg, Vrev)  # Fig.3.3
    INMDA_TBOA, U, Ud, IVC, Id, Id_from_IVC = TwoCompartments_VC(t, ZZZ,                    gmax_NMDA *mNMDA_TBOA,       Cell9.Vh, tau_m, Cell9.Gs, Cell9.VL, l, gamma, Mg, Vrev)  # Fig.3.4

    # Plotting
    if IfDraw:
        plt.figure(figsize=(8, 10))

        # Plot IAMPA(t)
        plt.subplot(411)
        plt.plot(t, IAMPA_TBOA, 'yellow', label='IAMPA_TBOA(t)')
        plt.plot(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA, 'gray', label='Exp: AMPA, TBOA')
        plt.title('Fig.3: IAMPA(t)')
        plt.xlabel('Time')
        plt.ylabel('Current')
        plt.grid(True)
        plt.legend()
        plt.xlim(0, 200)
        plt.ylim(None, 100)

        # Plot INMDA(t)
        plt.subplot(412)
        plt.plot(t, INMDA_TBOA, 'yellow', label='INMDA_TBOA(t)')
        plt.plot(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40, 'gray', label='Exp: NMDA, TBOA')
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
    Functional = Residual(t_Exp_AMPA_TBOA, I_Exp_AMPA_TBOA,         t, IAMPA_TBOA,              200) + \
                 Residual(t_Exp_NMDA_TBOA, I_Exp_NMDA_TBOA_min40,   t, INMDA_TBOA,              800)
    return Functional

def objective_function(params):
    #        ************
    result = MAIN_PROBLEM(IfDraw, params)
    #        ************
    print(round(result,4), ': amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D=', [round(param, 2) for param in params])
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
    print(round(result,4), ': amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0=', [round(param, 2) for param in params])
    return result

def objective_function4(params):
    #        ************
    result = TBOA_fitting(IfDraw, params)
    #        ************
    print(round(result,4), ': gmax_NMDA, beta, tau_glU0=', [round(param, 2) for param in params])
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
# AMPA_fitting(True, params=[amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0])
# func = objective_function3
# initial_guess            =[amplitude, gmax_AMPA, H_F, tau_F, F0, H_D, tau_D, tau_glU0, EAAT_perif, beta, glU0]
# # Perform optimization *******************************************************************************
# result = minimize(objective_function3, initial_guess, callback=save_history, options={'maxiter': 100}, method='Nelder-Mead')
# # ****************************************************************************************************

# # TBOA_fitting ***************************************************************************************
# TBOA_fitting(True, params=[gmax_NMDA, beta, tau_diff])
# func = objective_function4
# initial_guess = [gmax_NMDA, beta, tau_glU0]
# # Perform optimization *******************************************************************************
# result = minimize(objective_function4, initial_guess, callback=save_history, options={'maxiter': 100}, method='Nelder-Mead')
# # ****************************************************************************************************

# MAIN *************************************************************************************************
MAIN_PROBLEM(True, params=[amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D])
# ******************************************************************************************************
func = objective_function
initial_guess = [amplitude, gmax_AMPA, gmax_NMDA, gmax2_NMDA, tau_glU0, tau_diff, beta, glU0, EAAT_perif, tau_F, H_F, l, H_D, tau_D]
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
