# CLCDH: Causal Light-Cone Density Grid with Effective Horizon Detection

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

A zero-dependency Rust simulation (`std` only, no `unsafe`) of intelligence density spreading on a 3D lattice under strict light-cone causality, with analog (Painlevé-Gullstrand style) event horizons driven by a retarded potential field and measured clock-phase synchronization.

CLCDH models "intelligence" as a lattice field `I(x,t)` sourced and amplified at localized hubs, transported by moving signal packets, and shaped by an advective flow field derived from a retarded potential. Compact hubs can form closed surfaces where local inward flow speed reaches or exceeds light speed, so outgoing packets cannot cross outward while incoming packets can enter.

## What this is and is not

This is an **analog gravity and complex-systems toy model**, not a general relativity solver.

What is physically and mathematically real inside the model:

- Strict local light-cone causality of all dynamics (verified by bitwise perturbation tests outside `r = c*dt`, not just origin distance checks).
- Real dynamical horizon trapping: packets and test rays inside the primary closed horizon have measured outward escape probability near 0, while the same snapshot traced without the flow field has escape probability 1. Horizon fields change packet transport and matter deposition.
- Causally nucleated multiple hubs with distinct clock rates and measured clock-phase order parameters (coherent versus desynchronized populations) and domain interfaces from local signal-source competition.
- Measured (not imposed) power-law relation between horizon radius `R_H` and enclosed intelligence `M(<R_H)` inside the measured radius.

What is deliberately not claimed:

- Not Einstein's equations. `G_pot` and `c_flow` are free model constants. There is no spacetime metric tensor derived from Einstein's field equations; the flow construction is an acoustic/optical analog of Painlevé-Gullstrand light-cone tilting.
- `R_H` versus `M(<R_H)` is not linear `R_s = 2GM/c^2` point-mass scaling. Extended enclosed densities produce a measured power-law exponent of about `0.23` across hubs at default parameters (and `~0.37` along a single growing isolated hub's history). We report the fitted exponent and `R^2` rather than imposing a linear law.
- Not every measured `U = u_h` contour around a weak secondary overdensity acts as a strong trap in a crowded multi-body potential field. One-way trapping is demonstrated on the primary closed horizon and on isolated compact hubs against a no-flow control.
- Desynchronization means local clock phase decoherence relative to neighboring cells, not gravitational time dilation.
- Intelligence mass is not globally conserved: local logistic feedback adds or removes `I` according to local landscape capacity, and local decay removes it. Emission and absorption of packets are exact internal transfers, and an exact budget ledger accounts for every term.

## Model equations

Units: lattice cell spacing `dx = 1`, time step `dt = 1` tick, light speed `c` (cells per tick, default `1.0`).

### Local intelligence field

Each cell has intelligence density `I(x,t)` with logistic local feedback toward a smooth bumpy landscape capacity `K(x)`:

```text
feedback = growth_rate * I * (1 - I / K(x))
I_after_growth = max(0, I + feedback)
I_next = I_after_growth * (1 - decay) + packet_payload_absorbed - hub_draw
```

Plus local 6-neighbor diffusion with coefficient `D` (`0 <= D <= 0.16`, mirror Neumann boundary conditions) applied every `metric_stride = ceil(1/c)` ticks. Because diffusion is an explicit Jacobi stencil of reach 1 cell per `metric_stride` ticks, its propagation speed is at most `1 / metric_stride <= c` cells per tick.

Hub emission draws `emit_draw * I` per tick from a local source ball around each hub (radius 2 cells) and emits that exact payload as packets in isotropic directions. Packet payload removed from `I` equals packet payload created. Optional `source_power` (default `0`) injects external power into hub source cells and is tracked separately in the ledger.

### Retarded potential and flow field

A positive potential field `U(x,t)` relaxes by local 6-neighbor Jacobi iteration on the same `metric_stride` schedule:

```text
U_next[i] = (sum_{6 neighbors} U[nb] + G_pot * I[i]) / (6 + b_screen)
```

Boundary `U` is zero on the grid exterior. The flow vector points along local unit `grad U` (inward toward higher `U`):

```text
v_flow(x) = c_flow * sqrt(max(U, 0)) * unit(grad U)
speed_flow(x) = |v_flow(x)| = c_flow * sqrt(U)
```

Each packet moves continuously in 3D with intrinsic direction `u` and local flow:

```text
v_raw = c * u + v_flow(x)
v_packet = v_raw * min(1, c / |v_raw|)
p_new = p + v_packet
```

Every packet step therefore satisfies `|p_new - p| <= c` on the lattice. For a radially outward ray, the unscaled radial velocity is `c - speed_flow`. Where inward flow speed reaches `c`:

```text
speed_flow >= c   <=>   U >= u_h,  with u_h = (c / c_flow)^2
```

outgoing packets are pushed inward while incoming packets still move inward: a Painlevé-Gullstrand-like one-way trapping surface. Local flags `FLAG_HORIZON` (`U >= u_h`) and `FLAG_SURFACE` (thin shell around the `U = u_h` isosurface) are direct readouts of this local dynamical field.

### Measured `R_H` and self-consistent `M(<R_H)`

For each hub, diagnostic code samples `U` along 32 Fibonacci-sphere directions and records the outermost crossing of `U = u_h` (bisection-free linear interpolation between adjacent samples). The mean of these crossing radii is `R_H` when at least 24 of 32 directions close; `r_h_std` and `closure_frac` quantify anisotropy and closure. Enclosed mass `M(<R_H)` is summed over all grid cells inside the ball of measured radius `R_H`. A test independently re-sums `M(<R_H)` to verify self-consistency.

### Clocks, phase order, and domain ownership

Local cell clock phase advances each tick at `omega(I) = omega_base * (1 + I/i_ref)` where `omega_base = 2*pi/tau_0`, so local decision period is `tau_local(I) = tau_0 / (1 + I/i_ref)`. Neighbor phases couple by Kuramoto coupling on a causal phase stride. Packets carry the emitting hub's clock phase; on absorption they apply a phase-locked loop (PLL) correction to local phase.

Measured desynchronization uses the local 6-neighbor Kuramoto order parameter:

```text
r_local(i) = |(1/6) sum_{6 neighbors} exp(i * phase[nb])|
```

Active non-horizon cells with `r_local < coh_threshold` are flagged `FLAG_DESYNC` (desynchronized clocks). Active cells outside that set and not in a horizon are flagged coherent. All three active predicates are mutually exclusive and counted independently.

Each cell also keeps a local top-two credit reservoir for packet sources (`owner`, decaying `cred_a` and `cred_b` with swap hysteresis), updated only from locally absorbed packets. Speciation boundaries (`boundary_cells`, `boundary_pairs`) are active cells with neighboring active cells of a different `owner` (counted everywhere, including inside horizons). `owner_domains` counts connected owner regions of at least 50 active cells.

### Coordination density `rho` and `rho_crit`

The original coordination-density metric is retained and drives hub nucleation:

```text
tau_cross = 2 * r_coord / c
rho = I_mean_regional / tau_cross        (r_regional = 3-cell ball around lattice candidate site)
rho_crit (default) = i_ref * (tau_0 / tau_cross - 1) / tau_cross
```

Setting `rho = rho_crit` is algebraically equivalent to `tau_local(I) = tau_cross`: round-trip coordination light lag equals the local decision period. Candidate sites on a fixed jittered lattice (fixed positions, spacing `--hub-spacing`, no dynamic nonlocal information exchange) nucleate a hub when local `rho > rho_crit`. Nucleation checks run every `ceil(3/c)` ticks so the 3-cell regional averaging stencil never propagates information faster than `c`.

### Exact budget ledger

The ledger tracks seed `I`, source power added, logistic net delta, local decay, packet in-flight decay, boundary escape, and internal draw/absorption transfers, using Kahan compensated summation and exact telescoping deltas (`after_growth - iv`). Two independent identities are checked in tests:

```text
grid_I + packet_payload = seed + source_added + feedback_net - decay_lost - packet_decay_lost - boundary_escape
grid_I = seed + source_added + feedback_net + absorbed_to_i - drawn_to_packets - decay_lost
```

Typical relative residuals are `~2e-13`.

## Default run results

Run on release build, default config (`grid_size = 80`, `ticks = 120`, `c = 1`, `r_coord = 3`, `tau_0 = 12`, `i_ref = 9`, `rho_crit = 1.5` derived, `g_pot = 0.3`, `c_flow = 0.25`, `b_screen = 0.005`, `hub_spacing = 12`):

- At `t = 120`: `19` nucleated hubs, `18` active measured horizons (`closure_frac = 1.0` for primary hubs), `19` owner domains of at least 50 active cells, `12,988` owner boundary pairs.
- Clock phase order populations: `34,822` desynchronized active cells and `29,664` coherent active cells (plus `22,605` horizon-interior active cells; sum equals total active `87,091`).
- Expansion front radius `27.7` cells against causal bound `c*t = 120` (emergent speed `~0.23c` without any artificial front-driving term). Max packet step speed is `1.000000 = c`.
- Primary hub horizon (`R_H = 17.52` cells): outward probe escape fraction `0.000` from inside, `1.000` from outside, and `1.000` for the no-flow control on the same snapshot. Note that weaker secondary contours in crowded fields show higher leakage; per-hub `R_H` spans roughly `9.3` to `17.5` cells in this run.
- Measured power-law fit of `R_H` versus `M(<R_H)` across the 18 active horizons: exponent `0.229`, `R^2 = 0.9925` (fitted, not assumed).
- Radial mean `I` around the primary hub drops from `162.9` (`r ~ 1`) to `24.2` (`r ~ 9`) and `14.2` (`r ~ 11`), a power-law exponent of `-0.958` over `r in [1,11]` (`R^2 = 0.80`), followed by a low-density shoulder before the front.
- Ledger relative residuals: `2.01e-13` (combined) and `2.02e-13` (grid only). Bitwise-identical repeat runs.

Results are grid-size independent at default parameters for sizes `64`, `80`, and `96` (identical local outcomes), because the active region stays well inside grid boundaries at `t = 120`.

## Build, test, and run

Requires Rust `1.85+` (edition 2024).

```bash
cargo build --release
cargo run --release
cargo test --release
cargo clippy --all-targets -- -D warnings
```

Useful CLI invocations:

```bash
# Print all options with dynamic defaults from Config::default()
cargo run --release -- --help

# Override critical coordination density and potential coupling
cargo run --release -- --rho-crit 2.0 --g-eff 0.4

# Faster isolated single-hub run with strong one-way trapping
cargo run --release -- --rho-crit 1000 --ticks 120

# Run without writing PNG or CSV files
cargo run --release -- --no-output
```

Invalid arguments (for example `--c 0`, `--size 4`, `--rho-crit 0`, negative `--g-eff`, unknown flags) print a one-line `error: ...` message and exit with status `2` (no panic or backtrace). Output files are written only to the paths given by `--out`, `--csv`, `--hub-csv`, and `--radial-csv` (existing files at those paths are overwritten).

## Library use

The crate exposes both a library (`src/lib.rs`) and the `clcdh` binary:

```rust
use clcdh::config::Config;
use clcdh::sim::Sim;

let cfg = Config::default();
let mut sim = Sim::new(cfg).unwrap();
for _ in 0..120 {
    sim.step();
}
sim.refresh_diagnostics();
let stats = sim.stats();
println!("hubs={} horizons={}", stats.n_hubs, stats.active_horizons);
```

`step()` advances pure dynamics. `refresh_diagnostics()` computes read-only flags and per-hub horizon diagnostics and never changes the simulation state.

## Output files and color key

Default output filenames in the current working directory (all gitignored):

- `clcdh_3d.png` (pure-Rust PNG encoder using uncompressed zlib blocks, CRC32 and Adler32, verified by tests and standard decoders):
  - Left panel: equatorial slice at `z = N/2` (3x nearest-neighbor upscale).
  - Right panel: max-`I` projection along `z` with blended `U = u_h` isosurface overlay.
  - Colors: orange/red = inside horizon flow region (`U >= u_h`), yellow = `U = u_h` isosurface shell, green = owner speciation boundaries, purple = desynchronized active cells, blue/cyan = coherent active cells, dark blue = sparse/inactive.
- `clcdh_timeseries.csv`: per-10-tick time series (`t`, `total_i`, `packet_w`, `active`, `n_hubs`, `owner_domains`, `active_horizons`, cell counts for regimes, `boundary_cells`, `boundary_pairs`, `front_radius`, `causal_radius`, `mean_r_h`, `mean_mass`).
- `clcdh_hubs.csv`: per-report-tick per-hub snapshot (`mass_enc` is `M(<R_H)`, `r_h` is measured `R_H`, `r_h_std`, `closure_frac`, `rho_avg`, `tau_clock`, `active_horizon`, `owned_cells`, etc.).
- `clcdh_radial.csv`: final radial profile around hub 1 (`r_mid`, `count`, `mean_i`, `mean_u`, `phase_order`).

## Falsifiable test suite

`cargo test --release` runs 17 tests across library, CLI, and physics integration suites. Notable non-tautological checks:

- **Bitwise perturbation light-cone test**: two runs differing only by a localized `I` perturbation at time `t0` remain bitwise identical in `intelligence`, `u_pot`, `phase`, and `owner` at all cells with `r > c*(t - t0)`, for multiple positions and `c = 1.0` and `1.5`, while thousands of cells inside the cone change.
- **Same-snapshot horizon control**: outward ray escape fraction from inside the primary horizon is `< 0.05` with flow, `> 0.8` from outside, and `> 0.99` when flow is disabled on the exact same snapshot (pure trajectory tracing with no absorption).
- **Non-inert flow coupling**: enabling flow versus a `c_flow` near-zero control shifts the `I` field L1 norm by `> 5%` and retains live packets closer to the core.
- **Isolated growth scaling**: a single hub tracked over time yields a measured power-law `R_H` versus `M(<R_H)` fit with positive exponent and `R^2 > 0.85`.
- **Self-consistency and cross-path checks**: independently re-summing `M(<R_H)` matches reported `mass_enc`; predicate-computed counts match flag-bit counts; measured `R_H` versus `M(<R_H)` fit is checked for a positive exponent and high `R^2` (not a specific imposed exponent).
- **Coupling and threshold sensitivity**: changing `neighbor_sync` changes measured phase order; raising `--rho-crit` reduces hub count.
- **Ledger stress test**: high draw and growth rates that trigger overshoot clamping keep both ledger identities below `1e-9` relative residual.
- **CLI and packaging hygiene**: bad flags exit `2` with clean one-line errors and no backtrace; `--help` defaults match `Config::default()`; outputs parse and are deterministic across identical runs.

## Design constants and limits

- Grid side is validated in `[32, 256]` (protects against accidental multi-gigabyte allocations).
- Hard live-packet cap `1,000,000`: when reached, excess drawn payload is returned to source cells, so memory is bounded and the ledger stays exact.
- Hub nucleation safety cap `512` hubs per simulation.
- Outer grid boundary conditions: `U = 0` outside the grid (Dirichlet for potential), mirror Neumann for `I` diffusion, packets leaving the grid are counted in `boundary_escape`.

## CI policy

No GitHub Actions workflows are included. Local checks above are the standard verification path.

## Prior work, references, and originality

What is borrowed from established prior work (mechanisms and mathematics, cited above where relevant):

- **Painlevé-Gullstrand / river-model advection of light cones**: our packet transport law `v = c*u + v_flow` capped at lattice speed is an analog of outgoing and ingoing null velocities in Painlevé-Gullstrand coordinates, where flow speed relative to `c` sets an horizon at `v_flow = c`. Cite Hamilton and Lisle (2008).
- **Analog event horizons in fluid flow**: treating horizons as surfaces where medium flow exceeds signal propagation speed comes from Unruh's acoustic black-hole idea and the broader analogue gravity program (Unruh 1981; Barceló, Liberati, and Visser 2005).
- **Phase synchronization and delayed coupling**: local oscillator phases with Kuramoto neighbor coupling and packet-phase PLL pull draw on Kuramoto (1984), with delay-induced phase lag and lock degradation studied in delayed Kuramoto models (Yeung and Strogatz 1999).
- **Light-signal clock synchronization and light-time lag**: causal message delays and synchronization failure due to light travel time follow the classic Einstein light-signal synchronization problem (Einstein 1905).
- **Compute density and operation rate**: scaling local clock frequency with local intelligence density `omega(I)` is a toy analogy inspired by physical limits relating energy density to operation rate (Landauer 1961; Lloyd 2000). Those physical bounds apply to quantum/thermodynamic degrees of freedom, not directly to a lattice game, and we do not claim quantitative fidelity to them.

What is original to this repository:

- The specific composite algorithm CLCDH (local Jacobi intelligence and potential fields coupled to capped advective packet transport, regional density-triggered hub nucleation on a fixed lattice, local top-two packet-credit domain ownership, and measured `R_H` / `M(<R_H)` diagnostic definitions) was designed here and is not copied from a published model.
- All source code in this repository (grid engine, packet transport, horizon diagnostics, PNG encoder, CSV and report tooling, and falsifiable tests) was written here.

Provenance note: the research direction and five-round adversarial prompt came from the user; implementation and iterative refinement were performed with an LLM coding assistant, including multi-round adversarial model critiques. Validation claims in this README are backed by automated tests rather than by the review narrative itself. Speculative non-peer-reviewed essays elsewhere on the web discuss Schwarzschild-like bounds on computation or AGI, but this code does not derive from them.

### References

1. A. J. S. Hamilton and J. P. Lisle, "The river model of black holes", *American Journal of Physics* 76(6), 519-532 (2008). https://doi.org/10.1119/1.2830526
2. W. G. Unruh, "Experimental Black-Hole Evaporation?", *Physical Review Letters* 46(21), 1351-1353 (1981). https://doi.org/10.1103/PhysRevLett.46.1351
3. C. Barceló, S. Liberati, M. Visser, "Analogue Gravity", *Living Reviews in Relativity* 8, 12 (2005). https://doi.org/10.12942/lrr-2005-12
4. Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence*, Springer Series in Synergetics (Springer, 1984). https://doi.org/10.1007/978-3-642-69689-3
5. M. K. S. Yeung and S. H. Strogatz, "Time Delay in the Kuramoto Model of Coupled Oscillators", *Physical Review Letters* 82(3), 648-651 (1999). https://doi.org/10.1103/PhysRevLett.82.648
6. A. Einstein, "Zur Elektrodynamik bewegter Körper", *Annalen der Physik* 322(10), 891-921 (1905). https://doi.org/10.1002/andp.19053221004
7. S. Lloyd, "Ultimate physical limits to computation", *Nature* 406(6799), 1047-1054 (2000). https://doi.org/10.1038/35023282
8. R. Landauer, "Irreversibility and Heat Generation in the Computing Process", *IBM Journal of Research and Development* 5(3), 183-191 (1961). https://doi.org/10.1147/rd.53.0183

## Companion essay and live demo

- Read the essay with an embedded interactive simulation timeline: [How to Search for ET AI at the Speed of Light](https://awdemos.github.io/clcdh/)
- Open the full interactive simulation dashboard: [clcdh simulation dashboard](https://awdemos.github.io/clcdh/simulation.html)

## License

MIT, see `LICENSE`.
