use clcdh::config::Config;
use clcdh::io::radial_profile;
use clcdh::sim::{Sim, FLAG_DESYNC, FLAG_HORIZON};

fn run_sim(cfg: Config) -> Sim {
    let ticks = cfg.ticks;
    let mut sim = Sim::new(cfg).expect("valid config");
    for _ in 0..ticks {
        sim.step();
    }
    sim.refresh_diagnostics();
    sim
}

fn log_fit(pts: &[(f64, f64)]) -> (f64, f64) {
    let pts: Vec<(f64, f64)> = pts
        .iter()
        .filter(|(a, b)| *a > 0.0 && *b > 0.0)
        .map(|(a, b)| (a.ln(), b.ln()))
        .collect();
    let n = pts.len() as f64;
    assert!(n >= 3.0, "need >=3 points for fit");
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in pts {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    (sxy / sxx, (sxy * sxy) / (sxx * syy).max(1e-12))
}

#[test]
fn strict_perturbation_light_cone_causality() {
    for (px, py, pz, t0, dt, c) in [
        (32usize, 32usize, 32usize, 30u64, 35u64, 1.0f64),
        (36, 32, 32, 40, 45, 1.0),
        (34, 30, 33, 25, 30, 1.5),
    ] {
        let cfg = Config {
            grid_size: 64,
            ticks: t0 + dt,
            c,
            ..Config::default()
        };
        let mut a = Sim::new(cfg.clone()).unwrap();
        let mut b = Sim::new(cfg).unwrap();
        for _ in 0..t0 {
            a.step();
            b.step();
        }
        let idx = b.idx(px, py, pz);
        b.intelligence[idx] += 600.0;

        for _ in 0..dt {
            a.step();
            b.step();
        }

        let mut outside_diffs = 0usize;
        let mut inside_changed = 0usize;
        let horizon_radius = c * dt as f64;
        for i in 0..a.intelligence.len() {
            let (x, y, z) = a.coords(i);
            let r = ((x as f64 - px as f64).powi(2)
                + (y as f64 - py as f64).powi(2)
                + (z as f64 - pz as f64).powi(2))
            .sqrt();
            let different = a.intelligence[i] != b.intelligence[i]
                || a.u_pot[i] != b.u_pot[i]
                || a.phase[i] != b.phase[i]
                || a.owner[i] != b.owner[i];
            if r > horizon_radius + 1e-9 {
                if different {
                    outside_diffs += 1;
                }
            } else if different {
                inside_changed += 1;
            }
        }
        assert_eq!(
            outside_diffs, 0,
            "nonlocal influence outside causal cone r={horizon_radius} for perturbation at ({px},{py},{pz})"
        );
        assert!(inside_changed > 100, "perturbation had no effect inside light cone");
    }
}

#[test]
fn packet_speed_cap_and_origin_light_cone() {
    let cfg = Config {
        grid_size: 64,
        ticks: 80,
        ..Config::default()
    };
    let c = cfg.c;
    let mut sim = Sim::new(cfg).unwrap();
    for t in 0..80 {
        sim.step();
        assert!(sim.max_packet_step_speed() <= c + 1e-12);
        if t % 5 == 0 {
            sim.refresh_diagnostics();
            assert!(sim.stats().front_radius <= 2.0 + c * sim.time + 1e-9);
        }
    }
}

#[test]
fn horizons_trap_against_same_snapshot_no_flow_control() {
    // Primary hub of multi-hub default
    let sim = run_sim(Config {
        grid_size: 64,
        ticks: 120,
        ..Config::default()
    });
    let h1 = &sim.hubs[0];
    assert!(h1.active_horizon && h1.r_h > 3.0);
    let esc_in = sim.escape_fraction(h1.pos, 0.75 * h1.r_h, 1.05 * h1.r_h, 128, 180);
    let esc_out = sim.escape_fraction(h1.pos, 1.15 * h1.r_h, 1.6 * h1.r_h + 3.0, 128, 180);
    let esc_flat = sim.escape_fraction_flat(h1.pos, 0.75 * h1.r_h, 1.05 * h1.r_h, 128, 180);
    assert!(esc_in < 0.05, "inside escape too high: {esc_in}");
    assert!(esc_out > 0.8, "outside escape too low: {esc_out}");
    assert!(esc_flat > 0.99, "no-flow control should escape freely, got {esc_flat}");

    // Isolated single hub also traps cleanly
    let single = run_sim(Config {
        grid_size: 64,
        ticks: 120,
        rho_crit: Some(1000.0),
        ..Config::default()
    });
    let sh = &single.hubs[0];
    assert!(sh.active_horizon);
    let s_in = single.escape_fraction(sh.pos, 0.75 * sh.r_h, 1.05 * sh.r_h, 128, 180);
    let s_out = single.escape_fraction(sh.pos, 1.15 * sh.r_h, 1.6 * sh.r_h + 3.0, 128, 180);
    assert!(s_in < 0.05 && s_out > 0.8, "single hub trapping failed: in={s_in} out={s_out}");
}

#[test]
fn potential_and_flow_couple_to_transport_and_matter() {
    let with_flow = run_sim(Config {
        grid_size: 64,
        ticks: 80,
        c_flow: 0.25,
        ..Config::default()
    });
    let no_flow = run_sim(Config {
        grid_size: 64,
        ticks: 80,
        c_flow: 1e-9,
        ..Config::default()
    });
    let mut diff_i = 0.0;
    let mut sum_i = 0.0;
    for i in 0..with_flow.intelligence.len() {
        diff_i += (with_flow.intelligence[i] - no_flow.intelligence[i]).abs();
        sum_i += no_flow.intelligence[i];
    }
    let mean_packet_r = |s: &Sim| {
        let c0 = (s.size / 2) as f64;
        let ps = s.packets();
        if ps.is_empty() {
            return 0.0;
        }
        ps.iter()
            .map(|p| ((p.pos[0] - c0).powi(2) + (p.pos[1] - c0).powi(2) + (p.pos[2] - c0).powi(2)).sqrt())
            .sum::<f64>()
            / ps.len() as f64
    };
    assert!(mean_packet_r(&with_flow) < mean_packet_r(&no_flow), "flow should retain packets inward");
    assert!(diff_i / sum_i > 0.05, "matter distribution insensitive to flow: {}", diff_i / sum_i);
}

#[test]
fn emergent_domains_self_consistent_mass_and_measured_scaling() {
    let sim = run_sim(Config {
        grid_size: 64,
        ticks: 120,
        ..Config::default()
    });
    let s = sim.stats();
    assert!(s.n_hubs >= 8, "expected multi-hub nucleation, got {}", s.n_hubs);
    assert!(s.active_horizons >= 6, "expected active horizons, got {}", s.active_horizons);
    assert!(s.owner_domains >= 3, "expected multiple owner domains, got {}", s.owner_domains);
    assert!(s.desync_cells > 1000 && s.coherent_cells > 1000);
    assert!(s.boundary_pairs > 100);
    assert_eq!(s.horizon_cells + s.desync_cells + s.coherent_cells, s.active);

    // Cross-check predicate-based stats counts against flag bit counts (two separate code paths)
    let flag_h_count = (0..sim.flags.len())
        .filter(|&i| sim.intelligence[i] > sim.cfg.i_active && sim.flags[i] & FLAG_HORIZON != 0)
        .count();
    let flag_d_count = (0..sim.flags.len())
        .filter(|&i| sim.flags[i] & FLAG_DESYNC != 0)
        .count();
    assert_eq!(flag_h_count, s.horizon_cells);
    assert_eq!(flag_d_count, s.desync_cells);

    // M(<R_H) is truly enclosed mass inside measured R_H
    for h in &sim.hubs {
        if !h.active_horizon {
            continue;
        }
        let mut independent_mass = 0.0;
        for i in 0..sim.intelligence.len() {
            let (x, y, z) = sim.coords(i);
            let d2 = (x as f64 - h.pos[0]).powi(2) + (y as f64 - h.pos[1]).powi(2) + (z as f64 - h.pos[2]).powi(2);
            if d2 <= h.r_h * h.r_h {
                independent_mass += sim.intelligence[i];
            }
        }
        let rel = (independent_mass - h.mass_enc).abs() / h.mass_enc.max(1.0);
        assert!(rel < 1e-9, "mass_enc not self-consistent with M(<R_H): {rel}");
    }

    let pts: Vec<(f64, f64)> = sim
        .hubs
        .iter()
        .filter(|h| h.active_horizon)
        .map(|h| (h.mass_enc, h.r_h))
        .collect();
    let (slope, r2) = log_fit(&pts);
    assert!(slope > 0.1 && slope < 2.0 && r2 > 0.85, "poor scaling fit: b={slope} R2={r2}");

    // Radial fall-off of mean intelligence around primary hub
    let bins = radial_profile(&sim, sim.hubs[0].pos, 2.0, 24.0);
    let inner_mean: f64 = bins.iter().filter(|b| b.r_mid < 5.0).map(|b| b.mean_i).sum::<f64>() / 3.0;
    let mid_mean: f64 = bins.iter().filter(|b| b.r_mid >= 9.0 && b.r_mid < 13.0).map(|b| b.mean_i).sum::<f64>() / 2.0;
    assert!(inner_mean > 3.0 * mid_mean, "no radial fall-off: inner={inner_mean} mid={mid_mean}");
}

#[test]
fn measured_desync_responds_to_clock_coupling() {
    let coupled = run_sim(Config {
        grid_size: 64,
        ticks: 80,
        neighbor_sync: 0.25,
        ..Config::default()
    });
    let uncoupled = run_sim(Config {
        grid_size: 64,
        ticks: 80,
        neighbor_sync: 0.0,
        ..Config::default()
    });
    let mean_order = |s: &Sim| {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for i in 0..s.phase_order.len() {
            if s.intelligence[i] > s.cfg.i_active {
                sum += s.phase_order[i];
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f64 } else { 0.0 }
    };
    let d1 = mean_order(&coupled);
    let d0 = mean_order(&uncoupled);
    assert!((d1 - d0).abs() > 0.01, "phase order insensitive to neighbor coupling: {d1} vs {d0}");
}

#[test]
fn rho_crit_flag_controls_hub_nucleation() {
    let low = run_sim(Config {
        grid_size: 64,
        ticks: 120,
        rho_crit: Some(1.0),
        ..Config::default()
    });
    let high = run_sim(Config {
        grid_size: 64,
        ticks: 120,
        rho_crit: Some(6.0),
        ..Config::default()
    });
    assert!(
        low.hubs.len() > high.hubs.len(),
        "rho_crit did not suppress nucleation: low={} high={}",
        low.hubs.len(),
        high.hubs.len()
    );
}

#[test]
fn ledger_exact_under_strong_overshoot() {
    let sim = run_sim(Config {
        grid_size: 56,
        ticks: 70,
        emit_draw: 0.2,
        growth_rate: 0.5,
        decay: 0.3,
        absorption_rate: 0.25,
        source_power: 500.0,
        ..Config::default()
    });
    assert!(sim.ledger_relative_residual() < 1e-9, "combined ledger residual {}", sim.ledger_relative_residual());
    assert!(sim.grid_ledger_residual() < 1e-9, "grid ledger residual {}", sim.grid_ledger_residual());
}

#[test]
fn config_validation_rejects_invalid_values() {
    let bad: Vec<Config> = vec![
        Config { c: 0.0, ..Config::default() },
        Config { c: -1.0, ..Config::default() },
        Config { c: f64::NAN, ..Config::default() },
        Config { grid_size: 4, ..Config::default() },
        Config { grid_size: 100_000, ..Config::default() },
        Config { rho_crit: Some(0.0), ..Config::default() },
        Config { g_pot: -2.0, ..Config::default() },
        Config { diffusion: 0.5, ..Config::default() },
        Config { hub_spacing: 100.0, ..Config::default() },
        Config { emit_draw: 0.9, ..Config::default() },
    ];
    for cfg in bad {
        assert!(cfg.validate().is_err());
        assert!(Sim::new(cfg).is_err());
    }

    let ok = Config::default();
    let tau_lag = ok.tau_cross();
    let i_c = ok.i_crit();
    let tau_local_at_crit = ok.local_tau(i_c);
    assert!((tau_local_at_crit - tau_lag).abs() < 1e-9);
}

#[test]
fn isolated_single_hub_growth_scaling_is_measured_power_law() {
    let cfg = Config {
        grid_size: 64,
        ticks: 120,
        rho_crit: Some(1000.0),
        ..Config::default()
    };
    let mut sim = Sim::new(cfg).unwrap();
    let mut pts = Vec::new();
    for _ in 0..120 {
        sim.step();
        if sim.tick % 10 == 0 && sim.tick >= 40 {
            sim.refresh_diagnostics();
            let h = &sim.hubs[0];
            if h.active_horizon && h.mass_enc > 0.0 {
                pts.push((h.mass_enc, h.r_h));
            }
        }
    }
    let (slope, r2) = log_fit(&pts);
    assert!(slope > 0.15 && slope < 0.7, "single hub scaling slope outside expected band: {slope}");
    assert!(r2 > 0.85, "single hub growth scaling fit poor: R2={r2}");
}
