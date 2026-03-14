# Biophysically grounded model of glutamatergic synaptic transmission

Code accompanying the manuscript:

> **A biophysically grounded model of glutamatergic synaptic transmission integrating glutamate transport, receptor kinetics, and electrotonic effects**  
> A. V. Chizhov, S. L. Malkin, D. N. Khachatryan, A. V. Zaitsev  
> *Journal of Computational Neuroscience* (submitted / in revision)

---

## Overview

This repository contains the Python implementation of a seven-ODE model of
hippocampal CA1 glutamatergic synaptic transmission.  The model integrates:

- two-compartment (soma + dendrite) neuron electrodynamics,
- glutamate concentration dynamics in the synaptic cleft and the perisynaptic space,
- AMPA and NMDA receptor kinetics with differential glutamate sensitivity,
- presynaptic short-term facilitation and depression driven by perisynaptic glutamate,
- astrocytic glutamate uptake via EAAT2 transporters.

The model is fitted to whole-cell patch-clamp recordings from rat hippocampal
slices under control conditions and during broad-spectrum EAATs blockade with
TFB-TBOA (300 nM).

---

## Files

| File | Description |
|------|-------------|
| `EAAT_main10.py` | Main script: parameter definitions, ODE integration, fitting routines, plotting |
| `Pars_and_Functions10_numba.py` | Helper module: ODE right-hand side (Numba-JIT), activation and transporter functions, stimulus, experimental data loader |

**Experimental data files** :

| File | Contents |
|------|----------|
| `control_copy.atf` | AMPA currents, control |
| `tboa_70_nM.atf` | AMPA currents, TFB-TBOA |
| `2019-12-18_001Group1Series19.atf` | NMDA currents +40 / −20 mV, TFB-TBOA (Cell 9) |
| `2019-12-02_001Group1Series04.atf` | NMDA currents +40 / −20 mV, control (Cell 12) |
| `2018-11-16_001Group1Series8_CC_av.atf` | Voltage, current-clamp mode (Cell 0) |
| `2018-11-16_001Group1Series9_VC_av.atf` | Current, voltage-clamp mode (Cell 0) |

---

## Requirements

```
python >= 3.9
numpy
scipy
matplotlib
numba >= 0.57
```

Install dependencies with:

```bash
pip install numpy scipy matplotlib numba
```

---

## Quick start

Place all `.atf` data files in the same directory as the scripts, then run:

```bash
python EAAT_main10.py
```

On first run, Numba compiles the ODE kernel (~0.5 s).  Subsequent runs use the
cached binary.  The script will:

1. Load experimental recordings.
2. Set best-fit parameters (last assignment on lines 186–187).
3. Run `MAIN_PROBLEM` once with `IfDraw=True`, producing two figure windows and
   writing numerical results to `Fig2*.dat` / `Fig3*.dat` files.
4. Launch Nelder–Mead optimisation starting from those parameters
   (`maxiter = 500`); progress is printed to stdout and appended to
   `parameter_history.txt`.
5. Re-run with optimised parameters and save `Fit.png`.

To **skip optimisation** and only reproduce the published figures, comment out
the `minimize` call and the lines that follow it (lines 847–858).

---

## Model equations

### State vector

`y = [C_glu, C_glu_periph, F, D, mAMPA]`

| Variable | Description | Unit |
|----------|-------------|------|
| `C_glu` | Glutamate concentration, synaptic cleft | µM |
| `C_glu_periph` | Glutamate concentration, perisynaptic space | µM |
| `F` | Presynaptic facilitation factor | — |
| `D` | Presynaptic depression factor | — |
| `mAMPA` | AMPA receptor activation | — |

The neuronal voltages (soma `U`, dendrite `U_d`) are integrated separately in
`TwoCompartments_VC` / `TwoCompartments_CC_given_IVC`.

### ODE system (implemented in `System_of_ODEs_njit`)

```
dC_glu/dt        = (C_glu_periph − C_glu) / τ_glU  +  F · ν(t)          [eq. 12]

dC_glu_periph/dt = (C_glu − C_glu_periph) / (β · τ_glU)
                   + (C_glu_ref − C_glu_periph) / τ_diff
                   − α_periph · f_EAAT2(C_glu_periph)                     [eq. 13]

dF/dt = −(F − F₀) / τ_F  +  H_F · (1 − F) · C_glu_periph / k½          [eq. 15]

dD/dt = −(D − 1)  / τ_D  −  H_D · D · S_AMPA(C_glu)                     [eq. 16]

d(mAMPA)/dt = (−mAMPA + S_AMPA(C_glu) · D) / τ_AMPA                     [eq. 9]
```

**Note on eq. 12:** the depression factor `D` is not multiplied into the release
term in the current version (see comment `# 12.03.2026` in the source); the
glutamate release is modulated by `F` only.

**Note on eq. 16:** depression is driven by `S_AMPA(C_glu)` rather than
`C_glu_periph / k½`; this reflects the final fitted model (see comment
`# 12.03.2026`).

### Receptor sensitivity functions (eq. 11)

```
S_AMPA(x) = 1 / (1 + (1000 µM / x)^1.6)     EC50 = 1000 µM
S_NMDA(x) = 1 / (1 +   4.7 µM / x)           EC50 =  4.7 µM
```

### EAAT2 transporter (eq. 14)

```
f_EAAT2(C) = [(Na_e − Na_a)^1.5 / (50^1.5 + (Na_e − Na_a)^1.5)] · C / (k½ + C)
```

with Na_e = 130 mM, Na_a = 15 mM, k½ = 28 µM.

### Mg²⁺ block of NMDA channels (eq. 6)

```
f_NMDA(V, [Mg]_o) = 1 / (1 + ([Mg]_o / 3.57) · exp(−0.062 · V))
```

---

## Key parameters (best-fit values)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `amplitude` | 98.95 µM/ms | Glutamate release amplitude |
| `tau_glU0` | 3.08 ms | Cleft diffusion time |
| `tau_diff` | 3167 ms | Perisynaptic-to-bath diffusion time |
| `beta` | 153.7 | Volume ratio perisynaptic/cleft |
| `EAAT_perif` | 0.24 µM/ms | EAAT uptake rate α_periph |
| `glU0` | 0.06 µM | Background perisynaptic glutamate |
| `tau_F` | 293 ms | Facilitation decay time |
| `H_F` | 6.05 ms⁻¹ | Facilitation increment |
| `F0` | 0.54 | Resting facilitation |
| `H_D` | 1.9 | Depression increment |
| `tau_D` | 456 ms | Depression decay time |
| `gmax_AMPA` | 6222 nS | Maximum AMPA conductance (Cell 2) |
| `gmax_NMDA` | 85.2 nS | Maximum NMDA conductance (Cells 3/4) |
| `gmax2_NMDA` | 155 nS | Maximum NMDA conductance (Cell 3, ±40 mV) |
| `tau_m` | 11 ms | Membrane time constant |
| `gamma` | 2 | Dendrite/soma area ratio |
| `l` | 1.27 | Electrotonic parameter |
| `Mg` | 1 mM | Extracellular Mg²⁺ |

---

## Numba acceleration

`Pars_and_Functions10_numba.py` uses `@numba.njit(cache=True)` for the ODE
right-hand side and all functions called inside it (`Stim_5_njit`,
`S_AMPA_scalar`, `S_NMDA_scalar`, `fEAAT2_scalar`).  The JIT kernel is
pre-compiled at import time via `_warmup_numba()`.  The `System_of_ODEs`
wrapper preserves the `(y, t, Stim, t0, …, params)` signature expected by
`scipy.integrate.odeint`, so no changes to `EAAT_main10.py` are needed.

---

## Output files

Running the script produces:

| File | Contents |
|------|----------|
| `Fit.png` | Main figure: model vs. experiment for all four cells |
| `Sigmoids.png` | S_AMPA, S_NMDA, f_EAAT, f_NMDA curves |
| `Fig21_glU.dat` | C_glu(t) for all conditions |
| `Fig22_glU_perif.dat` | C_glu_periph(t) for all conditions |
| `Fig23_mAMPA.dat` | AMPA conductance (control and TBOA) |
| `Fig24_mNMDA.dat` | NMDA conductance (control and TBOA) |
| `Fig25_F.dat` | Facilitation F(t) and depression D(t) |
| `Fig27_U.dat` | Somatic and dendritic voltages |
| `Fig28_Id.dat` | Dendritic synaptic current |
| `Fig31–35_*.dat` | Additional current and voltage traces |
| `parameter_history.txt` | Parameter values at each optimiser iteration |

---

## Contact

Anton V. Chizhov — anton.v.chizhov@gmail.com  
Computational Neurophysics Laboratory, Institute for Theoretical Physics,  
University of Bremen, Germany
