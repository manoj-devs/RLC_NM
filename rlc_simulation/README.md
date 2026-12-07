# Interactive Simulation of Transient Response in RLC Circuits
### Using Euler and Modified Euler (Heun) Methods, validated against the analytical solution

---

## 1. Project overview

This is an interactive simulator for the **step response of a Series RLC circuit**.
The circuit equations are solved with **Euler's method** and the **Modified Euler method**
(explicit trapezoidal / Heun). Both are compared against the **exact analytical solution**.
As an extension, **classical RK4** and **Butcher's fifth-order Runge–Kutta (BRK5)** are
included. They show where Euler and Modified Euler sit on the accuracy ladder, following
Kafle et al., *BIBECHANA* 18(2), 2021.

The user can change the circuit (Vs, R, L, C) and the solver (duration T, step h). The app
then shows:

* a **Live Explorer**: move R, L, C or Vs and the damping class, the ζ scale and the voltage
  and current waveforms update immediately. The previous waveform is kept in grey, and a
  plain-language explanation says what changed and why.
* **Guided Experiments** (predict → run → observe → conclude) for underdamped, critically
  damped and overdamped circuits, plus Euler vs Modified Euler accuracy and step-size stability
* **automatic conclusions**, e.g. *"Modified Euler produced lower RMSE than Euler for the
  selected time step"*, generated from the computed metrics
* an **interactive 3D model** and an **animated schematic** of the circuit, driven by the
  simulated data:
  * glowing wires and direction arrows show the current
  * a sleeve shows the capacitor's charge level and turns orange on overshoot
  * energy columns show storage in L and C and the heat dissipated in R
  * a live KVL check, and a "what is happening now" description
* capacitor voltage, current, charge and **energy balance** versus time
* automatic **damping classification** with s-plane roots
* **error analysis**: point-wise absolute error, maximum error, MAE and RMSE
* a **time-step study** that measures each method's order of convergence, plus a
  **work-precision** comparison
* **stability regions** of all four methods with this circuit's hλ points
* a **step-by-step hand calculation** of the first steps of Euler and Modified Euler
* **what-if** and **side-by-side** comparisons and **preset experiments**
* **CSV / TXT / 300-dpi PNG exports** and a live **validation** page

Every number on screen is computed from the simulation; nothing is hard-coded.
The "Observations" text is produced by fixed rules applied to the computed numbers.
**No AI is used anywhere in the application.**

## 1a. Project scope (stated explicitly)

* **Circuit:** a series RLC circuit, a single loop with ideal, linear, constant R, L and C.
* **Input:** a DC step of Vs volts switched on at t = 0.
* **Initial conditions:** the capacitor is uncharged, q(0) = 0, and there is no current, i(0) = 0.
* **Methods:** explicit methods with a fixed time step h.
* **Primary comparison:** Euler vs Modified Euler (Heun), exactly as in the title.
  RK4 and Butcher RK5 are **optional advanced comparisons**. They are off by default and are
  switched on under *Run Simulation*.
* **Reference:** the exact closed-form solution, covering all three damping cases.

## 2. Problem statement

When a DC voltage is suddenly applied to a series RLC circuit, the current and the capacitor
voltage go through a *transient* before reaching DC steady state. The circuit obeys a
second-order ODE. That ODE has a closed-form solution, but real circuits are usually
simulated numerically. The project asks three questions:

1. How accurately do simple explicit methods (Euler, Modified Euler) reproduce the true transient?
2. How do accuracy, step size, stability and damping interact?
3. How much better are higher-order methods for the same amount of computation?

## 3. Objectives

1. Model the Series RLC circuit as a system of first-order state equations.
2. Implement Euler and Modified Euler (Heun) independently and correctly.
3. Implement the analytical solution for all three damping cases.
4. Quantify numerical error against the analytical reference.
5. Show experimentally that Euler is first-order and Heun is second-order accurate.
6. Extend the comparison to RK4 and Butcher RK5, measuring their orders of 4 and 5.
7. Provide an interactive, visual application for exploration and demonstration.

## 4. Mathematical model

Kirchhoff's Voltage Law around the loop:

```
Vs(t) = VR + VL + VC = R·i + L·di/dt + q/C
```

With the state y = [q, i]:

```
dq/dt = i
di/dt = (Vs(t) − R·i − q/C) / L          q(0) = 0,  i(0) = 0
```

**Characteristic values:**

| Symbol | Formula | Meaning |
|---|---|---|
| α | R/(2L) | Neper frequency |
| ω0 | 1/√(LC) | Undamped natural frequency |
| ζ | α/ω0 = (R/2)√(C/L) | Damping ratio |
| ωd | √(ω0² − α²) | Damped frequency |
| Q | 1/(2ζ) | Quality factor |
| R_crit | 2√(L/C) | Critical resistance |

**Defaults:** Vs = 10 V, R = 10 Ω, L = 1 H, C = 0.01 F, T = 2 s and h = 0.001 s.
This gives α = 5 s⁻¹, ω0 = 10 rad/s and ζ = 0.5, an **underdamped** circuit.

**Energy:** the source delivers Vs·q. This equals the energy stored in C (q²/2C), plus the
energy stored in L (Li²/2), plus the heat lost in R (∫Ri² dt). The app checks this balance.

## 5. Numerical methods

| Method | Order | Slopes per step | Update |
|---|---|---|---|
| Euler | 1 | 1 | y[n+1] = y[n] + h·f(t[n], y[n]) |
| Modified Euler (Heun) | 2 | 2 | predictor yp = y[n] + h·k1; corrector y[n+1] = y[n] + (h/2)(k1 + k2) |
| RK4 (extension) | 4 | 4 | y[n+1] = y[n] + (h/6)(k1 + 2k2 + 2k3 + k4) |
| Butcher RK5 (extension) | 5 | 6 | y[n+1] = y[n] + (h/90)(7k1 + 32k3 + 12k4 + 32k5 + 7k6) |

Euler written out for the circuit:
```
q[n+1] = q[n] + h·i[n]
i[n+1] = i[n] + h·(Vs − R·i[n] − q[n]/C)/L        (both use the previous state)
```
Modified Euler is the **Heun / explicit trapezoidal** variant:
```
k1 = f(t_n, y_n)
yp = y_n + h·k1
k2 = f(t_n + h, yp)
y[n+1] = y_n + (h/2)(k1 + k2)
```
It updates charge and current together.

**Stability.** For y′ = A·y, each step multiplies an eigen-mode by R(z), where z = hλ:

| Method | R(z) |
|---|---|
| Euler | 1 + z |
| Heun | 1 + z + z²/2 |
| RK4 | Taylor series up to z⁴/24 |
| Butcher RK5 | Taylor series up to z⁵/120, plus z⁶/640 |

A method is stable when |R(hλ)| ≤ 1 for every eigenvalue λ. For the underdamped circuit,
Euler needs **h < 2α/ω0² = R·C**. The app computes R(z) exactly from each method's Butcher
tableau and plots the stability regions.

## 6. Analytical reference

| Case | Condition | vC(t) | i(t) |
|---|---|---|---|
| Underdamped | α < ω0 | Vs[1 − e^(−αt)(cos ωd t + (α/ωd) sin ωd t)] | (Vs/(L ωd)) e^(−αt) sin ωd t |
| Critically damped | \|ζ − 1\| < 10⁻⁶ | Vs[1 − (1 + αt)e^(−αt)] | (Vs/L) t e^(−αt) |
| Overdamped | α > ω0 | Vs[1 − (s2 e^(s1 t) − s1 e^(s2 t))/(s2 − s1)] | (Vs/L)(e^(s1 t) − e^(s2 t))/(s1 − s2) |

In the overdamped case s1,2 = −α ± √(α² − ω0²). In all cases q(t) = C·vC(t).
Critical damping is detected with a **tolerance**, not exact floating-point equality.

## 7. Technologies used

| Tool | Purpose |
|---|---|
| Python 3.10+ | Language |
| Streamlit | Interactive web app (runs locally) |
| NumPy | Numerical arrays and solvers |
| Pandas | Tables and CSV export |
| Plotly | Interactive charts (zoom, pan, hover, legend toggle, PNG download) |
| three.js r149 (bundled) | 3D circuit model; MIT licence; works offline |
| Matplotlib | Static 300-dpi PNG export |
| Pytest | Automated mathematical tests |

The app does not use SciPy, paid APIs or cloud services. It works without internet once the
packages are installed.

## 8. Project structure

```
rlc_simulation/
├── app.py                     Streamlit UI: 15 sections, widgets, layout
├── run_app.bat                One-click Windows launcher
├── requirements.txt
├── README.md
├── .streamlit/config.toml     Light theme
├── core/                      Pure numerics (no UI code)
│   ├── circuit_model.py       Parameters, validation, state equations, damping, stability report
│   ├── euler.py               Euler's method
│   ├── modified_euler.py      Heun / explicit trapezoidal method
│   ├── runge_kutta.py         RK4, Butcher RK5, Butcher tableaux, stability polynomials
│   ├── analytical_solution.py Exact solution for all three damping cases
│   └── error_analysis.py      Error metrics, simulation runner, time-step study, energy, hand-calc table
├── components/                Presentation
│   ├── circuit_diagram.py     Live SVG schematic
│   ├── circuit_3d.py          3D model + animated schematic (three.js)
│   ├── plots.py               Plotly figures + Matplotlib export
│   ├── dashboard.py           CSS, number formatting, rule-based observations, summary text
│   └── static/three.min.js    Bundled 3D library (+ licence)
│   ├── explain.py             Scope, explanations, conclusions, guided experiments (rule-based)
├── tests/                     49 automated tests
└── outputs/                   Place to save exported files
```

## 9. Installation (Windows), no virtual environment needed

1. **Install Python 3.10 or newer** from <https://www.python.org/downloads/windows/>.
   During setup, tick **"Add python.exe to PATH"**.
2. **Unzip** the project, for example to `D:\Projects\rlc_simulation`.

### Option A: one click
Double-click **`run_app.bat`**. It installs the packages (the first time only) and opens the
app in your browser.

### Option B: PowerShell
```powershell
cd D:\Projects\rlc_simulation
python -m pip install --user -r requirements.txt
python -m streamlit run app.py
```
Always type `python -m pip` and `python -m streamlit`.

* If `python` is not recognised, use `py` instead.
* If you see **"OpenBLAS error: Memory allocation still failed"**, run
  `$env:OPENBLAS_NUM_THREADS="1"` first. `app.py` and `run_app.bat` already set this.
* Keep the PowerShell window open while using the app. Closing it stops the app.

## 10. Running the tests

```powershell
python -m pytest -v
```
All 49 tests should pass. These tests cover the numerical functions and the explanation text.
The visual features were checked separately in a real browser: every page loads, the Live
Explorer updates, a guided experiment runs, and the 3D lab plays, pauses, seeks and switches
views without JavaScript errors.

## 11. Using the app (demo order that works well)

1. **Overview**: key values, the schematic, the **conclusions**, the vC graph and observations.
2. **Live Explorer**: drag R from small to large and watch under, critical and over damping
   happen, with the explanation.
3. **Guided Experiments**: run 1 → 2 → 3, predicting each first, then 4 (accuracy) and
   5 (stability).
4. **Circuit Setup**: sliders and exact-value boxes, presets, live validation, equations.
5. **Circuit Lab (3D)**: press Play and rotate the board. Switch to Schematic, then drag the
   time slider. Show that V_R + V_L + V_C = Vs at every instant.
6. **Run Simulation**: choose methods, run, and see the stability table and the algorithms.
7. **Responses**: voltage, current, charge and energy, with a time probe.
8. **Damping Analysis**: drag R to watch under, critical and over damping and the s-plane roots.
9. **Error Analysis**: max error, MAE and RMSE for every method.
10. **Time-Step Study**: observed orders of 1, 2, 4 and 5, and the work-precision plot.
11. **Stability**: choose the *Euler unstable* preset or a large h and watch × leave the region.
12. **Step-by-Step Calculation**: the first steps with numbers, as on paper.
13. **What-if & Comparison**: change one parameter, or show methods side by side.
14. **Data & Export**: CSV, error table, TXT summary and 300-dpi PNG.
15. **Validation**: about 15 PASS/FAIL checks.

To show your own details on the Overview page, edit `PROJECT_INFO` near the top of `app.py`.

## 12. Example results (actual output of this implementation)

**A. Default circuit (h = 0.001 s), RMSE in vC:**

| Method | RMSE in vC |
|---|---|
| Euler | 1.26 × 10⁻² V |
| Modified Euler | 4.18 × 10⁻⁵ V (about 300 times better) |
| RK4 | about 10⁻¹⁰ V |
| Butcher RK5 | about 10⁻¹⁴ V (round-off level) |

**B. Time-step study (default circuit, max |error| in vC):**

| h (s) | Euler | Heun | RK4 | Butcher RK5 |
|---|---|---|---|---|
| 0.02 | 9.07 × 10⁻¹ | 5.04 × 10⁻² | 1.10 × 10⁻⁴ | 5.26 × 10⁻⁷ |
| 0.01 | 4.20 × 10⁻¹ | 1.18 × 10⁻² | 6.72 × 10⁻⁶ | 1.39 × 10⁻⁸ |
| 0.005 | 2.03 × 10⁻¹ | 2.87 × 10⁻³ | 4.14 × 10⁻⁷ | 3.97 × 10⁻¹⁰ |
| 0.001 | 3.94 × 10⁻² | 1.12 × 10⁻⁴ | 6.54 × 10⁻¹⁰ | 1.19 × 10⁻¹³ |
| Observed order | ≈ 1.0 | ≈ 2.0 | ≈ 4.0 | ≈ 5.1 (until round-off) |

**C. Damping presets:**
* R = 4 Ω: underdamped with large overshoot.
* R = 20 Ω: critically damped; fastest response with no overshoot.
* R = 60 Ω: overdamped and slow.

**D. Instability:** the *Euler unstable* preset uses h = 0.06 s, which exceeds R·C = 0.04 s.
Euler's error grows without bound while the other methods stay stable. The app shows this
in the graphs, the 3D lab and the stability plot.

**E. Energy:** at steady state, half of the source energy is stored in C and half has become
heat in R, for any value of R.

## 13. Validation approach

* **Unit tests (49):**
  * hand-calculated first steps
  * fast solvers equal generic integrators
  * exact results for y′ = −y
  * analytical initial conditions, steady state and KVL residual
  * continuity across critical damping
  * theoretical vs measured overshoot
  * error metrics and input validation
  * stability limits and stability polynomials
  * observed orders 1, 2, 4 and 5
  * accuracy ranking BRK5 < RK4 < Heun < Euler
  * energy balance
  * the hand-calculation table matches the solvers
  * the explanation text and guided-experiment answers agree with the computed results
* **Live checks:** the *Validation* page re-checks these for whatever parameters you choose.
  It also shows FAIL honestly, for example when h is too large.

## 14. Limitations and future improvements

* Only a DC step source with zero initial conditions has an analytical reference. Sinusoidal
  or pulse sources and non-zero q(0), i(0) could be added.
* Only explicit methods are used. Implicit methods (backward Euler, trapezoidal) would stay
  stable for stiff circuits.
* There is no adaptive step-size control, which an RK45 method could provide.
* The solvers are plain Python loops for readability. The step count is capped at 500,000.
* Parallel RLC and coupled circuits are not modelled.
* The 3D model is a visualisation of the computed numbers, not a field simulation.

---

## 15. Module guide (for the viva)

**`core/circuit_model.py`.**
* `CircuitParams` holds the inputs. `validate_params` rejects invalid ones.
* `time_grid` builds tₙ = n·h by multiplication, so no rounding drift accumulates.
* `make_rhs` returns f(t, y).
* `characteristics` computes α, ω0, ζ, ωd, Q, R_crit and the roots.
* `classify_damping` uses a tolerance band around ζ = 1.
* `stability_report` finds the eigenvalues of A. It evaluates |R(hλ)| for every method and
  finds each method's largest stable h.

**`core/euler.py` and `core/modified_euler.py`.**
They contain the textbook formulas written out (`euler_rlc`, `heun_rlc`) and generic vector
versions (`euler_solve`, `heun_solve`). The tests prove the two versions are identical.

**`core/runge_kutta.py`.**
* Holds RK4 and Butcher RK5 (fast and generic versions).
* `TABLEAUS` stores the Butcher tableau (A, b, c) of all four methods.
* `stability_polynomial` computes R(z) = 1 + Σ (bᵀA^(k−1)e) z^k exactly. This works because
  A is nilpotent for explicit methods.

**`core/analytical_solution.py`.**
`analytical_rlc` gives the exact vC, i and q for the damping case reported by
`characteristics`.

**`core/error_analysis.py`.**
* `run_simulation` runs the chosen methods and the exact solution on one shared grid.
* `error_metrics` returns max, MAE and RMSE. `error_table` and `results_dataframe` build the tables.
* `timestep_experiment` measures the observed order. It ignores errors below 10⁻¹¹
  (round-off).
* `energy` does the energy bookkeeping.
* `step_details` returns every intermediate value of the first steps, for hand checking.
* `response_metrics` measures peak, overshoot, rise time and settling time from data.

**`components/circuit_3d.py`.**
* `build_payload` down-samples the chosen solution. It computes V_L = L·di/dt **from the
  data**, so the live KVL sum is a genuine check. It also computes the energies and the
  resistor colour bands.
* `circuit_lab_html` builds a self-contained page with the bundled three.js library.
* In the 3D view:
  * dot speed is proportional to i(t)
  * resistor glow is proportional to R·i²
  * coil rings are proportional to |i|
  * capacitor glow is proportional to vC
  * voltage bars show V_R, V_L and V_C
* The 2D view draws the same quantities on a textbook schematic.

**`components/circuit_diagram.py`.**
The static SVG schematic with live values.

**`components/plots.py`.**
All Plotly figures use one consistent palette:
* responses, errors, damping family and s-plane roots
* log-log convergence and work-precision
* stability regions (contour of |R(z)| = 1) and energy
* what-if and side-by-side

It also contains the Matplotlib PNG export.

**`components/explain.py`.**
All the plain-language text, produced by fixed rules from computed numbers:
* `scope_lines` states the modelling assumptions.
* `damping_reason` explains the damping class from ζ and R_crit.
* `explain_change` explains what changed between two settings (ζ, ω₀, class, overshoot) and
  why the final values do not change.
* `conclusions` gives the result statements.
* `EXPERIMENTS` and `experiment_observations` drive the guided experiments.

A test checks that every experiment's expected answer matches what the simulation computes.

**`components/dashboard.py`.**
Contains the CSS, number formatting, the rule-based observations and the summary report.

**`app.py`.**
The Streamlit front end. It keeps the canonical parameters in `st.session_state`, syncs each
slider with its number box, re-runs automatically when inputs change (this can be switched
off) and routes to the 15 sections. All maths is delegated to `core/`.

### Likely viva questions

* **Why two first-order equations?**
  Euler, Heun and RK methods are defined for y′ = f(t, y). The state [q, i] gives exactly that.
* **Why is Heun more accurate than Euler?**
  It averages the slopes at both ends of the step (the trapezoidal rule). This cancels the
  O(h²) local error term, so the global error is O(h²).
* **The paper says BRK5 is best. Does that contradict your project?**
  No. Accuracy rises with order: Euler (1) < Heun (2) < RK4 (4) < BRK5 (5). This project
  focuses on Euler vs Modified Euler and adds RK4 and BRK5 to confirm the ladder.
  The work-precision plot shows BRK5 wins even for the same amount of computation.
* **Why can Euler blow up?**
  For λ = −α ± jωd, |1 + hλ|² = 1 − 2hα + h²ω0². This exceeds 1 when h > 2α/ω0² = R·C.
* **Why does BRK5's error stop falling at about 10⁻¹⁴?**
  That is double-precision round-off. The method is already more accurate than the computer
  can represent.
* **Why use a tolerance for critical damping?**
  Floating-point values like 2√(L/C) rarely equal R exactly. Near ζ = 1 the three formulas
  agree, which a test checks.
* **What happens at steady state?**
  The inductor acts as a short circuit and the capacitor as an open circuit, so i → 0 and
  vC → Vs. Half the supplied energy is stored in C and half is lost in R.
