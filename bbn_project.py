import numpy as np
import scipy as sp
import astropy.units as u
from astropy import constants as cst
import matplotlib.pyplot as plt
from tqdm import tqdm

plt.style.use('latex')


class BBNsolver:
    def __init__(self, Ti, Tf, Omega_b0=0.05, Neff=3):
        """
        Ti: initial temperature [K].
        Tf: final temperature [K].
        Omega_b0: baryon density parameter.
        Neff: effective number of neutrino species.
        """
        self.lnT = np.linspace(np.log(Ti), np.log(Tf), int(1e5))
        self.Ti, self.Tf = Ti, Tf
        self.Neff = Neff

        self.T0 = 2.725
        self.H0 = 70 * u.km/u.s/u.Mpc
        self.H0 = self.H0.cgs.value

        self.Omega_r0 = (
            (8*np.pi**3/45)
            * (cst.G.value/self.H0**2)
            * (cst.k_B.value*self.T0)**4
            / (cst.hbar.value**3*cst.c.value**5)
            * (1 + Neff * 7/8 * (4/11)**(4/3))
        )
        self.Omega_b0 = Omega_b0
        self.rhob0 = Omega_b0 * 3*self.H0**2/(8*np.pi*cst.G.cgs.value)
        

    def T_nu(self, T):
        """Neutrino temperature"""
        return (4/11)**(1/3)*T

    def calc_gamma_np(self, T, q):
        """Calculates reaction rate for n <-> p"""
        tau = 1700
        Z = 5.93/(T/1e9)
        Z_nu = 5.93/(self.T_nu(T)/1e9)

        x = np.linspace(1, 50, int(1e3))
        y = (x + q)**2*(x**2 - 1)**(1/2)*x / (
            (1 + np.exp(x*Z))*(1 + np.exp(-(x + q)*Z_nu))
        ) + (x - q)**2*(x**2 - 1)**(1/2)*x / (
            (1 + np.exp(-x*Z))*(1 + np.exp((x - q)*Z_nu))
        )

        return sp.integrate.simpson(y=y, x=x) / tau
        

    def gamma(self, T):
        """Calculates reaction rates Gamma for given temp T."""
        Gamma = {}
        a = self.T0/T
        T9 = T/1e9
        rhob = self.rhob0/(a**3)
        q = 2.53
        
        Gamma["n-p"] = self.calc_gamma_np(T, q)
        Gamma["p-n"] = self.calc_gamma_np(T, -q)

        # Reaction (1)
        Gamma["np-D"] = 2.5e4*rhob
        Gamma["D-n"] = Gamma["D-p"] = 1.17e14*T9**(3/2)*np.exp(-25.82*T9**(-1))

        # Reaction (2)
        Gamma["pD-He3"] = (2.23e3*rhob*T9**(-2/3) * np.exp(-3.72*T9**(-1/3)) \
                        *(1 + 0.112*T9**(1/3) + 3.38*T9**(2/3) + 2.65*T9))
        Gamma["He3-pD"] = (1.63e10*Gamma["pD-He3"]/rhob * T9**(3/2)*np.exp(-63.75*T9**(-1)))

        # Reaction (3)
        Gamma["nD-T"] = rhob*(75.5 + 1250*T9)
        Gamma["T-nD"] = (1.63e10*Gamma["nD-T"]/rhob * T9**(3/2) * np.exp(-72.62*T9**(-1)))

        # Reaction (4)
        Gamma["nHe3-pT"] = 7.06e8*rhob
        Gamma["pT-nHe3"] = Gamma["nHe3-pT"] * np.exp(-8.864*T9**(-1))

        # Reaction (5)
        Gamma["pT-He4"] = (2.87e4*rhob * T9**(-2/3) * np.exp(-3.87*T9**(-1/3)) \
                        * (1 + 0.108*T9**(1/3) + 0.466*T9**(2/3) + 0.352*T9 + 0.3*T9**(4/3) + 0.576*T9**(5/3)))
        Gamma["He4-pT"] = (2.59e10*Gamma["pT-He4"]/rhob * T9**(3/2) * np.exp(-229.9*T9**(-1)))

        # Reaction (6)
        Gamma["nHe3-He4"] = 6e3*rhob*T9
        Gamma["He4-nHe3"] = (2.6e10*Gamma["nHe3-He4"]/rhob * T9**(3/2) * np.exp(-238.8*T9**(-1)))

        # Reaction (7)
        Gamma["DD-nHe3"] = (3.9e8*rhob * T9**(-2/3) * np.exp(-4.26*T9**(-1/3)) \
                        * (1 + 0.0979*T9**(1/3) + 0.642*T9**(2/3) + 0.44*T9))
        Gamma["nHe3-DD"] = 1.73*Gamma["DD-nHe3"] * np.exp(-37.94*T9**(-1))

        # Reaction (8)
        Gamma["DD-pT"] = Gamma["DD-nHe3"]
        Gamma["pT-DD"] = 1.73*Gamma["DD-pT"] * np.exp(-46.8*T9**(-1))

        # Reaction (9)
        Gamma["DD-He4"] = (24.1*rhob * T9**(-2/3) * np.exp(-4.26*T9**(-1/3)) \
                        * (T9**(2/3) + 0.685*T9 + 0.152*T9**(4/3) + 0.265*T9**(5/3)))
        Gamma["He4-DD"] = (4.5e10*Gamma["DD-He4"]/rhob * T9**(3/2) * np.exp(-276.7*T9**(-1)))

        # Reaction (10)
        Gamma["DHe3-He4p"] = 2.6e9*rhob * T9**(-3/2) * np.exp(-2.99*T9**(-1))
        Gamma["He4p-DHe3"] = 5.5*Gamma["DHe3-He4p"] * np.exp(-213*T9**(-1))

        # Reaction (11)
        Gamma["DT-He4n"] = 1.38e9*rhob * T9**(-3/2) * np.exp(-0.745*T9**(-1))
        Gamma["He4n-DT"] = 5.5*Gamma["DT-He4n"] * np.exp(-204.1*T9**(-1))

        # Reaction (15)
        Gamma["He3T-He4D"] = (3.88e9*rhob * T9**(-2/3) * np.exp(-7.72*T9**(-1/3)) \
                            * (1 + 0.054*T9**(1/3)))
        Gamma["He4D-He3T"] = 1.59*Gamma["He3T-He4D"] * np.exp(-166.2*T9**(-1))

        # Reaction (16)
        Gamma["He3He4-Be7"] = (4.8e6*rhob * T9**(-2/3) * np.exp(-12.8*T9**(-1/3)) \
                            * (1 + 0.0326*T9**(1/3) - 0.219*T9**(2/3) - 0.0499*T9 + 0.0258*T9**(4/3) + 0.015*T9**(5/3)))
        Gamma["Be7-He3He4"] = (1.12e10*Gamma["He3He4-Be7"]/rhob * T9**(3/2) * np.exp(-18.42*T9**(-1)))

        # Reaction (17)
        Gamma["THe4-Li7"] = (5.28e5*rhob * T9**(-2/3) * np.exp(-8.08*T9**(-1/3)) \
                            * (1 + 0.0516*T9**(1/3)))
        Gamma["Li7-THe4"] = (1.12e10*Gamma["THe4-Li7"]/rhob * T9**(3/2) * np.exp(-28.63*T9**(-1)))

        # Reaction (18)
        Gamma["nBe7-pLi7"] = 6.74e9*rhob
        Gamma["pLi7-nBe7"] = Gamma["nBe7-pLi7"] * np.exp(-19.07*T9**(-1))

        # Reaction (20)
        Gamma["pLi7-He4He4"] = (1.42e9*rhob * T9**(-2/3) * np.exp(-8.47*T9**(-1/3)) \
                            * (1 + 0.0493*T9**(1/3)))
        Gamma["He4He4-pLi7"] = 4.64*Gamma["pLi7-He4He4"] * np.exp(-201.3*T9**(-1))

        # Reaction (21)
        Gamma["nBe7-He4He4"] = 1.2e7*rhob*T9
        Gamma["He4He4-nBe7"] = 4.64*Gamma["nBe7-He4He4"] * np.exp(-220.4*T9**(-1))

        return Gamma

    def solve_np(self):
        """Boltzmann solver for only neutrinos and protons."""
        q = 2.53
        # Derivatives
        def RHS(lnT, Y):
            T = np.exp(lnT)
            Y_n, Y_p = Y
            a = self.T0/T
            H = self.H0*np.sqrt(self.Omega_r0)/(a**2)

            dY_ndlnT = -(1/H) * (
                Y_p*self.calc_gamma_np(T, -q) - Y_n*self.calc_gamma_np(T, q)
            )
            dY_pdlnT = -(1/H) * (
                Y_n*self.calc_gamma_np(T, q) - Y_p*self.calc_gamma_np(T, -q)
            )

            return dY_ndlnT, dY_pdlnT
        
        # Initial values
        Y_ni = 1 / (1 + np.exp((cst.m_n - cst.m_p)*cst.c**2/(cst.k_B*self.Ti*u.K)))
        Y_pi = 1 - Y_ni
        
        # Solve
        solution = sp.integrate.solve_ivp(
            RHS,
            (np.log(self.Ti), np.log(self.Tf)),
            (Y_ni, Y_pi),
            method="Radau",
            rtol=1e-12,
            atol=1e-12,
            dense_output=True,
        )
        self.Y = solution.sol(self.lnT)

    def solve_npD(self):
        """Boltzmann solver for only neutrinos, protons and deuterium."""
        q = 2.53
        # Derivatives
        def RHS(lnT, Y):
            T = np.exp(lnT)
            Y_n, Y_p, Y_D = Y

            a = self.T0/T
            H = self.H0*np.sqrt(self.Omega_r0)/(a**2)
            rhob = self.rhob0/(a**3)
            gamma_np_D = 2.5e4*rhob
            gamma_D_n = gamma_D_p = (
                4.68e9*gamma_np_D/rhob*(T/1e9)**(3/2) * np.exp(-25.82*(T/1e9)**(-1))
            )
            
            dY_ndlnT = -(1/H) * (
                Y_p*self.calc_gamma_np(T, -q) - Y_n*self.calc_gamma_np(T, q)
                + (gamma_D_n*Y_D - gamma_np_D*Y_n*Y_p)
            )
            dY_pdlnT = -(1/H) * (
                Y_n*self.calc_gamma_np(T, q) - Y_p*self.calc_gamma_np(T, -q)
                + (gamma_D_p*Y_D - gamma_np_D*Y_n*Y_p)
            )
            dY_DdlnT = (-(1/H) * (-gamma_D_p*Y_D + gamma_np_D*Y_n*Y_p))

            return dY_ndlnT, dY_pdlnT, dY_DdlnT

        # Initial values
        Y_ni = 1 / (1 + np.exp((cst.m_n - cst.m_p)*cst.c**2/(cst.k_B*self.Ti*u.K)))
        Y_pi = 1 - Y_ni
        Y_Di = 0
        
        # Solve
        solution = sp.integrate.solve_ivp(
            RHS,
            (np.log(self.Ti), np.log(self.Tf)),
            (Y_ni, Y_pi, Y_Di),
            method="Radau",
            rtol=1e-12,
            atol=1e-12,
            dense_output=True,
        )
        self.Y = solution.sol(self.lnT)

    def solve_abundances(self):
        """Boltzmann solver for all elements."""
        # Derivatives
        def RHS(lnT, Y):
            T = np.exp(lnT)
            Y_n, Y_p, Y_D, Y_T, Y_He3, Y_He4, Y_Li7, Y_Be7 = Y
            a = self.T0 / T
            H = self.H0 * np.sqrt(self.Omega_r0) / (a**2)
            gamma = self.gamma(T)

            dY_ndlnT = -(1/H) * (
                Y_p * gamma["p-n"]
                - Y_n * gamma["n-p"]
                + gamma["D-n"] * Y_D
                - gamma["np-D"] * Y_n * Y_p
                + gamma["T-nD"] * Y_T
                - gamma["nD-T"] * Y_n * Y_D
                + gamma["pT-nHe3"] * Y_p * Y_T
                - gamma["nHe3-pT"] * Y_n * Y_He3
                + gamma["He4-nHe3"] * Y_He4
                - gamma["nHe3-He4"] * Y_n * Y_He3
                + 0.5 * gamma["DD-nHe3"] * Y_D * Y_D
                - gamma["nHe3-DD"] * Y_n * Y_He3
                + gamma["DT-He4n"] * Y_D * Y_T
                - gamma["He4n-DT"] * Y_He4 * Y_n
                + gamma["pLi7-nBe7"] * Y_p * Y_Li7
                - gamma["nBe7-pLi7"] * Y_n * Y_Be7
                + 0.5 * gamma["He4He4-nBe7"] * Y_He4 * Y_He4
                - gamma["nBe7-He4He4"] * Y_n * Y_Be7
            )

            dY_pdlnT = -(1/H) * (
                Y_n * gamma["n-p"]
                - Y_p * gamma["p-n"]
                + gamma["D-p"] * Y_D
                - gamma["np-D"] * Y_n * Y_p
                + gamma["He3-pD"] * Y_He3
                - gamma["pD-He3"] * Y_p * Y_D
                + gamma["nHe3-pT"] * Y_n * Y_He3
                - gamma["pT-nHe3"] * Y_p * Y_T
                + gamma["He4-pT"] * Y_He4
                - gamma["pT-He4"] * Y_p * Y_T
                + 0.5 * gamma["DD-pT"] * Y_D * Y_D
                - gamma["pT-DD"] * Y_p * Y_T
                + gamma["DHe3-He4p"] * Y_D * Y_He3
                - gamma["He4p-DHe3"] * Y_He4 * Y_p
                + gamma["nBe7-pLi7"] * Y_n * Y_Be7
                - gamma["pLi7-nBe7"] * Y_p * Y_Li7
                + 0.5 * gamma["He4He4-pLi7"] * Y_He4 * Y_He4
                - gamma["pLi7-He4He4"] * Y_p * Y_Li7
            )

            dY_DdlnT = -(1/H) * (
                gamma["np-D"] * Y_n * Y_p
                - gamma["D-n"] * Y_D
                + gamma["He3-pD"] * Y_He3
                - gamma["pD-He3"] * Y_p * Y_D
                + gamma["T-nD"] * Y_T
                - gamma["nD-T"] * Y_n * Y_D
                + 2 * gamma["nHe3-DD"] * Y_n * Y_He3
                - gamma["DD-nHe3"] * Y_D * Y_D
                + 2 * gamma["pT-DD"] * Y_p * Y_T
                - gamma["DD-pT"] * Y_D * Y_D
                + 2 * gamma["He4-DD"] * Y_He4
                - gamma["DD-He4"] * Y_D * Y_D
                + gamma["He4p-DHe3"] * Y_He4 * Y_p
                - gamma["DHe3-He4p"] * Y_D * Y_He3
                + gamma["He4n-DT"] * Y_He4 * Y_n
                - gamma["DT-He4n"] * Y_D * Y_T
                + gamma["He3T-He4D"] * Y_He3 * Y_T
                - gamma["He4D-He3T"] * Y_He4 * Y_D
            )

            dY_TdlnT = -(1/H) * (
                gamma["nD-T"] * Y_n * Y_D
                - gamma["T-nD"] * Y_T
                + gamma["nHe3-pT"] * Y_n * Y_He3
                - gamma["pT-nHe3"] * Y_p * Y_T
                + gamma["He4-pT"] * Y_He4
                - gamma["pT-He4"] * Y_p * Y_T
                + 0.5 * gamma["DD-pT"] * Y_D * Y_D
                - gamma["pT-DD"] * Y_p * Y_T
                + gamma["He4n-DT"] * Y_He4 * Y_n
                - gamma["DT-He4n"] * Y_D * Y_T
                + gamma["He4D-He3T"] * Y_He4 * Y_D
                - gamma["He3T-He4D"] * Y_He3 * Y_T
                + gamma["Li7-THe4"] * Y_Li7
                - gamma["THe4-Li7"] * Y_T * Y_He4
            )

            dY_He3dlnT = -(1/H) * (
                gamma["pD-He3"] * Y_p * Y_D
                - gamma["He3-pD"] * Y_He3
                + gamma["pT-nHe3"] * Y_p * Y_T
                - gamma["nHe3-pT"] * Y_n * Y_He3
                + gamma["He4-nHe3"] * Y_He4
                - gamma["nHe3-He4"] * Y_n * Y_He3
                + 0.5 * gamma["DD-nHe3"] * Y_D * Y_D ###
                - gamma["nHe3-DD"] * Y_n * Y_He3
                + gamma["He4p-DHe3"] * Y_He4 * Y_p
                - gamma["DHe3-He4p"] * Y_D * Y_He3
                + gamma["He4D-He3T"] * Y_He4 * Y_D
                - gamma["He3T-He4D"] * Y_He3 * Y_T
                + gamma["Be7-He3He4"] * Y_Be7
                - gamma["He3He4-Be7"] * Y_He3 * Y_He4
            )

            dY_He4dlnT = -(1/H) * (
                gamma["pT-He4"] * Y_p * Y_T
                - gamma["He4-pT"] * Y_He4
                + gamma["nHe3-He4"] * Y_n * Y_He3
                - gamma["He4-nHe3"] * Y_He4
                + 0.5 * gamma["DD-He4"] * Y_D * Y_D
                - gamma["He4-DD"] * Y_He4
                + gamma["DHe3-He4p"] * Y_D * Y_He3
                - gamma["He4p-DHe3"] * Y_He4 * Y_p
                + gamma["DT-He4n"] * Y_D * Y_T
                - gamma["He4n-DT"] * Y_He4 * Y_n
                + gamma["He3T-He4D"] * Y_He3 * Y_T
                - gamma["He4D-He3T"] * Y_He4 * Y_D
                + gamma["Be7-He3He4"] * Y_Be7
                - gamma["He3He4-Be7"] * Y_He3 * Y_He4
                + gamma["Li7-THe4"] * Y_Li7
                - gamma["THe4-Li7"] * Y_T * Y_He4
                + 2 * gamma["pLi7-He4He4"] * Y_p * Y_Li7
                - gamma["He4He4-pLi7"] * Y_He4 * Y_He4
                + 2 * gamma["nBe7-He4He4"] * Y_n * Y_Be7
                - gamma["He4He4-nBe7"] * Y_He4 * Y_He4
            )

            dY_Li7dlnT = -(1/H) * (
                gamma["THe4-Li7"] * Y_T * Y_He4
                - gamma["Li7-THe4"] * Y_Li7
                + gamma["nBe7-pLi7"] * Y_n * Y_Be7
                - gamma["pLi7-nBe7"] * Y_p * Y_Li7
                + 0.5 * gamma["He4He4-pLi7"] * Y_He4 * Y_He4
                - gamma["pLi7-He4He4"] * Y_p * Y_Li7
            )

            dY_Be7dlnT = -(1/H) * (
                gamma["He3He4-Be7"] * Y_He3 * Y_He4
                - gamma["Be7-He3He4"] * Y_Be7
                + gamma["pLi7-nBe7"] * Y_p * Y_Li7
                - gamma["nBe7-pLi7"] * Y_n * Y_Be7
                + 0.5 * gamma["He4He4-nBe7"] * Y_He4 * Y_He4
                - gamma["nBe7-He4He4"] * Y_n * Y_Be7
            )

            return (
                dY_ndlnT,
                dY_pdlnT,
                dY_DdlnT,
                dY_TdlnT,
                dY_He3dlnT,
                dY_He4dlnT,
                dY_Li7dlnT,
                dY_Be7dlnT,
            )

        # Initial values
        Y_ni = 1 / (1 + np.exp((cst.m_n - cst.m_p)*cst.c**2/(cst.k_B*self.Ti*u.K)))
        Y_pi = 1 - Y_ni
        Y_i = np.array([Y_ni, Y_pi, 0, 0, 0, 0, 0, 0])
        
        # Solve
        solution = sp.integrate.solve_ivp(
            RHS,
            (np.log(self.Ti), np.log(self.Tf)),
            Y_i,
            method="Radau",
            rtol=1e-12,
            atol=1e-12,
            dense_output=True,
        )
        self.Y_callable = solution.sol
        self.Y = solution.sol(self.lnT)


    def plot_np_abundances(self):
        """Plot solutions for Y_n and Y_p"""
        lnT, Y_n, Y_p = self.lnT, self.Y[0], self.Y[1]
        T = np.exp(lnT)

        # Equilibrium values
        Y_neq = 1 / (1 + np.exp((cst.m_n.value-cst.m_p.value)*cst.c.value**2/(cst.k_B.value*T)))
        Y_peq = 1 - Y_neq

        # Total: sum(A_i*Y_i)
        sum_abund = Y_n + Y_p

        fig, ax = plt.subplots(1, 1)
        ax.plot(T, Y_n, color="tab:blue", label=r"n")
        ax.plot(T, Y_p, color="tab:orange", label=r"p")
        ax.plot(T, Y_neq, color="tab:blue", linestyle="dotted")
        ax.plot(T, Y_peq, color="tab:orange", linestyle="dotted")
        ax.plot(T, sum_abund, color="black", linestyle="dotted", label=r"$\sum A_iY_i$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2)
        ax.set_xlim(1e8, 1e11)
        ax.set_xlabel(r"T[K]")
        ax.set_ylabel(r"Mass fraction [$A_iY_i$]")
        ax.grid(True)
        ax.invert_xaxis()
        ax.legend()

    def plot_npD_abundances(self):
        """Plot solutions for Y_n, Y_p and Y_D."""
        lnT, Y_n, Y_p, Y_D = self.lnT, self.Y[0], self.Y[1], self.Y[2]
        T = np.exp(lnT)

        # Equilibrium values
        Y_neq = 1 / (1 + np.exp((cst.m_n.value - cst.m_p.value)*cst.c.value**2/(cst.k_B.value*T)))
        Y_peq = 1 - Y_neq

        # Total: sum(A_i*Y_i)
        sum_abund = Y_n + Y_p + 2*Y_D

        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        ax.plot(T, Y_n, color="tab:blue", label=r"n")
        ax.plot(T, Y_p, color="tab:orange", label=r"p")
        ax.plot(T, Y_neq, color="tab:blue", linestyle="dotted")
        ax.plot(T, Y_peq, color="tab:orange", linestyle="dotted")
        ax.plot(T, 2 * Y_D, color="tab:green", label="D")
        ax.plot(T, sum_abund, color="black", linestyle="dotted", label=r"$\sum A_iY_i$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2)
        ax.set_xlim(1e8, 1e11)
        ax.set_xlabel(r"T[K]", fontsize=18)
        ax.set_ylabel(r"Mass fraction [$A_iY_i$]", fontsize=18)
        ax.grid(True)
        ax.invert_xaxis()
        ax.legend(fontsize=16)

    def plot_abundances(self):
        """Plot solutions for all Y_i."""
        Y_n, Y_p, Y_D, Y_T, Y_He3, Y_He4, Y_Li7, Y_Be7 = self.Y
        T = np.exp(self.lnT)

        sum_abund = Y_n + Y_p + 2*Y_D + 3*Y_T \
                + 3*Y_He3 + 4*Y_He4 + 7*Y_Li7 + 7*Y_Be7

        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        ax.plot(T, Y_n, label=r"n")
        ax.plot(T, Y_p, label=r"p")
        ax.plot(T, 2 * Y_D, label=r"D")
        ax.plot(T, 3 * Y_T, label=r"T")
        ax.plot(T, 3 * Y_He3, label=r"He3")
        ax.plot(T, 4 * Y_He4, label=r"He4")
        ax.plot(T, 7 * Y_Li7, label=r"Li7")
        ax.plot(T, 7 * Y_Be7, label=r"Be7")
        ax.plot(T, sum_abund, color="black", linestyle="dotted", label=r"$\sum A_iY_i$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-11, 5)
        ax.set_xlim(1e7, 1e11)
        ax.set_xlabel(r"T[K]", fontsize=18)
        ax.set_ylabel(r"Mass fraction [$A_iY_i$]", fontsize=18)
        ax.grid(True)
        ax.invert_xaxis()
        ax.legend(fontsize=16)


def test_Omega_b0(N):
    """Find optimal Omega_b0"""
    Ti, Tf = 100e9, 0.01e9
    Omega_b0 = np.logspace(-2, 0, N)
    sim_data = np.zeros((N,8))
    
    for i in tqdm(range(N), desc='Finding optimal Omega_b0'):
        bbn = BBNsolver(Ti, Tf, Omega_b0=Omega_b0[i])
        bbn.solve_abundances()
        Y0 = bbn.Y[:,-1]
        Y0[Y0<1e-20] = 1e-20
        sim_data[i] = Y0
    
    # Interpolate solutions
    lnY0_sim = np.log(sim_data)
    lnY0 = sp.interpolate.CubicSpline(Omega_b0, lnY0_sim)
    Omega_b0_interp = np.logspace(-2,0,int(1e5))
    Y0 = np.exp(lnY0(Omega_b0_interp))
    
    Y_p = Y0[:,1]
    Y_D = Y0[:,2]
    Y_He3 = Y0[:,3] + Y0[:,4]
    Y_He4 = Y0[:,5]
    Y_Li7 = Y0[:,6] + Y0[:,7]
    
    calculated = np.array([Y_D/Y_p, 4*Y_He4, Y_Li7/Y_p])
    observed = np.array([2.57e-5, 0.254, 1.6e-10])
    sigmas = np.array([0.03e-5, 0.003, 0.3e-10])
    
    # Chi^2
    chi2 = np.zeros(Y0.shape[0])
    for i in range(Y0.shape[0]):
        calc = calculated[:,i]
        chi2[i] = np.sum((calc-observed)**2/(sigmas**2))
    
    # Probability distribution
    marginal_likelihood = sp.integrate.simpson(y=np.exp(-0.5*chi2), x=Omega_b0_interp)
    P = np.exp(-0.5*chi2)/marginal_likelihood
    
    # Best-fit value for Omega_b0
    i_opt = np.argmax(P)
    optimal_Omega_b0 = Omega_b0_interp[i_opt]
    
    fig, axs = plt.subplots(3, 1, figsize=(6,8), height_ratios=[0.2,0.6,0.2])
    
    axs[0].plot(Omega_b0_interp, 4*Y_He4, color='tab:brown', label=r'$\mathrm{He}^4$')
    axs[0].axhspan(0.254-0.003, 0.254+0.003, facecolor='tab:brown', alpha=0.3, edgecolor='tab:brown')
    axs[0].axvline(optimal_Omega_b0, color='black', linestyle='dotted')
    axs[0].set_xscale('log')
    axs[0].set_xlim(0.01,1)
    axs[0].set_ylim(0.2, 0.3)
    axs[0].set_ylabel(r'$4Y_{\mathrm{He}^4}$')
    axs[0].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[0].label_outer()
    axs[0].legend()
    
    axs[1].plot(Omega_b0_interp, Y_D/Y_p, color='tab:green', label=r'D')
    axs[1].plot(Omega_b0_interp, Y_He3/Y_p, color='tab:purple', label=r'$\mathrm{He}^3$')
    axs[1].plot(Omega_b0_interp, Y_Li7/Y_p, color='tab:pink', label=r'$\mathrm{Li}^7$')
    axs[1].axhspan((2.57-0.03)*1e-5, (2.57+0.03)*1e-5, facecolor='tab:green', alpha=0.3, edgecolor='tab:green')
    axs[1].axhspan((1.6-0.3)*1e-10, (1.6+0.3)*1e-10, facecolor='tab:pink', alpha=0.3, edgecolor='tab:pink')
    axs[1].axvline(optimal_Omega_b0, color='black', linestyle='dotted')
    axs[1].set_ylabel(r'$Y_i/Y_p$')
    axs[1].set_xscale('log')
    axs[1].set_yscale('log')
    axs[1].set_xlim(0.01,1)
    axs[1].set_ylim(1e-11, 1e-3)
    axs[1].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[1].label_outer()
    axs[1].legend()
    
    axs[2].plot(Omega_b0_interp, P, color='black')
    axs[2].axvline(optimal_Omega_b0, color='black', linestyle='dotted', 
                   label=r'$\chi^2 =$'+f' {np.min(chi2):.3f}\n'+r'$\Omega_{b0} =$'+f' {optimal_Omega_b0:.5f}')
    axs[2].set_xscale('log')
    axs[2].set_xlim(0.01,1)
    axs[2].set_xlabel(r'$\Omega_{b0}$')
    axs[2].set_ylabel(r'$\mathcal{P}$')
    axs[2].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[2].legend()
    
def test_Neff(N):
    """Find optimal Neff"""
    Ti, Tf = 100e9, 0.01e9
    Neff = np.linspace(1, 5, N)
    sim_data = np.zeros((N,8))
    
    for i in tqdm(range(N), desc='Finding optimal Neff'):
        bbn = BBNsolver(Ti, Tf, Neff=Neff[i])
        bbn.solve_abundances()
        Y0 = bbn.Y[:,-1]
        Y0[Y0<1e-20] = 1e-20
        sim_data[i] = Y0
    
    # Interpolate solutions
    lnY0_sim = np.log(sim_data)
    lnY0 = sp.interpolate.CubicSpline(Neff, lnY0_sim)
    Neff_interp = np.linspace(1, 5, int(1e4))
    Y0 = np.exp(lnY0(Neff_interp))
    
    Y_p = Y0[:,1]
    Y_D = Y0[:,2]
    Y_He3 = Y0[:,3] + Y0[:,4]
    Y_He4 = Y0[:,5]
    Y_Li7 = Y0[:,6] + Y0[:,7]
    
    calculated = np.array([Y_D/Y_p, 4*Y_He4, Y_Li7/Y_p])
    observed = np.array([2.57e-5, 0.254, 1.6e-10])
    sigmas = np.array([0.03e-5, 0.003, 0.3e-10])
    
    # Chi^2 
    chi2 = np.zeros(Y0.shape[0])
    for i in range(Y0.shape[0]):
        calc = calculated[:,i]
        chi2[i] = np.sum((calc-observed)**2/(sigmas**2))
    
    # Probability distribution
    marginal_likelihood = sp.integrate.simpson(y=np.exp(-0.5*chi2), x=Neff_interp)
    P = np.exp(-0.5*chi2)/marginal_likelihood
    
    # Best-fit value for Neff
    i_opt = np.argmax(P)
    optimal_Neff = Neff_interp[i_opt]
    
    fig, axs = plt.subplots(4, 1, figsize=(6,8))
    
    axs[0].plot(Neff_interp, 4*Y_He4, color='tab:brown', label=r'$\mathrm{He}^4$')
    axs[0].axhspan(0.254-0.003, 0.254+0.003, facecolor='tab:brown', alpha=0.3, edgecolor='tab:brown')
    axs[0].axvline(optimal_Neff, color='black', linestyle='dotted')
    axs[0].set_xlim(1,5)
    axs[0].set_ylim(0.2, 0.3)
    axs[0].set_ylabel(r'$4Y_{\mathrm{He}^4}$')
    axs[0].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[0].label_outer()
    axs[0].legend()
    
    axs[1].plot(Neff_interp, Y_D/Y_p, color='tab:green', label=r'D')
    axs[1].plot(Neff_interp, Y_He3/Y_p, color='tab:purple', label=r'$\mathrm{He}^3$')
    axs[1].plot(Neff_interp, Y_Li7/Y_p, color='tab:pink', label=r'$\mathrm{Li}^7$')
    axs[1].axhspan((2.57-0.03)*1e-5, (2.57+0.03)*1e-5, facecolor='tab:green', alpha=0.3, edgecolor='tab:green')
    axs[1].axvline(optimal_Neff, color='black', linestyle='dotted')
    axs[1].set_ylabel(r'$Y_i/Y_p$')
    axs[1].set_xlim(1,5)
    axs[1].set_ylim(1e-5, 4e-5)
    axs[1].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[1].label_outer()
    axs[1].legend()
    
    axs[2].plot(Neff_interp, Y_Li7/Y_p, color='tab:pink', label=r'$\mathrm{Li}^7$')
    axs[2].axhspan((1.6-0.3)*1e-10, (1.6+0.3)*1e-10, facecolor='tab:pink', alpha=0.3, edgecolor='tab:pink')
    axs[2].axvline(optimal_Neff, color='black', linestyle='dotted')
    axs[2].set_ylabel(r'$Y_i/Y_p$')
    axs[2].set_xlim(1,5)
    axs[2].set_ylim(1e-10, 5e-10)
    axs[2].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[2].label_outer()
    axs[2].legend()
    
    axs[3].plot(Neff_interp, P, color='black')
    axs[3].axvline(optimal_Neff, color='black', linestyle='dotted', 
                   label=r'$\chi^2 =$'+f' {np.min(chi2):.3f}\n'+r'$N_\mathrm{eff} =$'+f' {optimal_Neff:.5f}')
    axs[3].set_xlim(1,5)
    axs[3].set_xlabel(r'$N_\mathrm{eff}$')
    axs[3].set_ylabel(r'$\mathcal{P}$')
    axs[3].tick_params(which='both', bottom=True, left=True, top=True, right=True, direction='in')
    axs[3].legend()   
    

# Ti, Tf = 100e9, 0.01e9
# bbn = BBNsolver(Ti, Tf)

# Problem g
# Neutrons and protons
# bbn.solve_np()
# bbn.plot_np_abundances()

# # Problem i
# # Neutrons, protons and Deuterium
# bbn.solve_npD()
# bbn.plot_npD_abundances() 

# # Problem j
# # All elements
# bbn.solve_abundances()
# bbn.plot_abundances()

# # Problem k and l
# # Find optimal Omega_b0 and Neff
test_Omega_b0(18)
# test_Neff(10)

plt.show()
