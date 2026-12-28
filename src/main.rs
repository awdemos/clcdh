use clcdh::config::Config;
use clcdh::io::{radial_profile, write_hubs, write_radial, write_timeseries, RadialBin};
use clcdh::png::write_png_rgb;
use clcdh::sim::{Sim, Stats, FLAG_BOUNDARY, FLAG_DESYNC, FLAG_HORIZON, FLAG_SURFACE};
use std::io::Write;

struct Cli {
    cfg: Config,
    out_png: Option<String>,
    csv: Option<String>,
    hub_csv: Option<String>,
    radial_csv: Option<String>,
    snap_dir: Option<String>,
    snap_step: u64,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            cfg: Config::default(),
            out_png: Some("clcdh_3d.png".to_string()),
            csv: Some("clcdh_timeseries.csv".to_string()),
            hub_csv: Some("clcdh_hubs.csv".to_string()),
            radial_csv: Some("clcdh_radial.csv".to_string()),
            snap_dir: None,
            snap_step: 10,
        }
    }
}

fn help_text() -> String {
    let d = Config::default();
    let rc = d
        .rho_crit
        .map(|x| x.to_string())
        .unwrap_or_else(|| format!("derived {:.4}", d.rho_crit()));
    let lines = [
        "CLCDH: causal light-cone grid with analog horizons and retarded clock sync".to_string(),
        "Usage: clcdh [OPTIONS]".to_string(),
        String::new(),
        "Options:".to_string(),
        format!("  --size N              grid side in cells [default: {}]", d.grid_size),
        format!("  --ticks N             simulation ticks [default: {}]", d.ticks),
        format!("  --c V                 light speed in cells/tick [default: {}]", d.c),
        format!("  --r-coord V           local coordination radius in cells [default: {}]", d.r_coord),
        format!("  --rho-crit V          critical density I/tau_cross [default: {rc}]"),
        format!("  --tau-0 V             base local decision period in ticks [default: {}]", d.tau_0),
        format!("  --i-ref V             reference intelligence for clock rate [default: {}]", d.i_ref),
        format!("  --i-carry V           base landscape carrying capacity [default: {}]", d.i_carry),
        format!("  --growth-rate F       local logistic growth rate [default: {}]", d.growth_rate),
        format!("  --decay F             local intelligence decay fraction per tick [default: {}]", d.decay),
        format!("  --diffusion F         local diffusion coefficient (0 to 0.16) [default: {}]", d.diffusion),
        format!("  --g-eff V, --g-pot V  potential source coupling G [default: {}]", d.g_pot),
        format!("  --b-screen V          potential screening coefficient [default: {}]", d.b_screen),
        format!("  --c-flow V            flow coefficient v_flow = c_flow*sqrt(U) [default: {}]", d.c_flow),
        format!("  --seed-i V            initial per-cell seed intelligence [default: {}]", d.seed_i),
        format!("  --source-power F      local source power injected per hub per tick [default: {}]", d.source_power),
        format!("  --emit-draw F         per-tick draw from hub reservoir into packets [default: {}]", d.emit_draw),
        format!("  --rays-per-tick N     packets emitted per hub per tick [default: {}]", d.rays_per_tick),
        format!("  --absorption F        base per-tick packet absorption probability [default: {}]", d.absorption_rate),
        format!("  --deep-absorption F   absorption probability inside deep sink [default: {}]", d.deep_absorption_rate),
        format!("  --u-sink-factor F     sink threshold multiple of horizon potential [default: {}]", d.u_sink_factor),
        format!("  --packet-decay F      packet payload decay fraction per tick [default: {}]", d.packet_decay),
        format!("  --i-active F          active intelligence threshold [default: {}]", d.i_active),
        format!("  --pll-gain F          clock phase-lock gain per absorbed packet [default: {}]", d.pll_gain),
        format!("  --neighbor-sync F     local neighbor Kuramoto coupling [default: {}]", d.neighbor_sync),
        format!("  --coh-threshold F     phase order threshold for desync flag [default: {}]", d.coh_threshold),
        format!("  --hub-spacing V       lattice site spacing in cells [default: {}]", d.hub_spacing),
        "  --out PATH            output PNG [default: clcdh_3d.png]".to_string(),
        "  --csv PATH            time series CSV [default: clcdh_timeseries.csv]".to_string(),
        "  --hub-csv PATH        per-hub CSV [default: clcdh_hubs.csv]".to_string(),
        "  --radial-csv PATH     radial profile CSV [default: clcdh_radial.csv]".to_string(),
        "  --snap-dir DIR        also write 2-panel PNG frames into DIR".to_string(),
        format!("  --snap-step N         tick interval between snapshot frames [default: {}]", Cli::default().snap_step),
        "  --no-output           write no files".to_string(),
        "  -h, --help            show this help and exit".to_string(),
    ];
    lines.join("\n")
}

fn next_val<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    let raw = args
        .next()
        .ok_or_else(|| format!("missing value for {flag}"))?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid value '{raw}' for {flag}"))
}

fn parse_args() -> Result<Option<Cli>, String> {
    let mut cli = Cli::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                say(&help_text())?;
                return Ok(None);
            }
            "--size" => cli.cfg.grid_size = next_val(&mut args, "--size")?,
            "--ticks" => cli.cfg.ticks = next_val(&mut args, "--ticks")?,
            "--c" => cli.cfg.c = next_val(&mut args, "--c")?,
            "--r-coord" => cli.cfg.r_coord = next_val(&mut args, "--r-coord")?,
            "--rho-crit" => cli.cfg.rho_crit = Some(next_val(&mut args, "--rho-crit")?),
            "--tau-0" => cli.cfg.tau_0 = next_val(&mut args, "--tau-0")?,
            "--i-ref" => cli.cfg.i_ref = next_val(&mut args, "--i-ref")?,
            "--i-carry" => cli.cfg.i_carry = next_val(&mut args, "--i-carry")?,
            "--growth-rate" => cli.cfg.growth_rate = next_val(&mut args, "--growth-rate")?,
            "--decay" => cli.cfg.decay = next_val(&mut args, "--decay")?,
            "--diffusion" => cli.cfg.diffusion = next_val(&mut args, "--diffusion")?,
            "--g-eff" | "--g-pot" => cli.cfg.g_pot = next_val(&mut args, "--g-eff")?,
            "--b-screen" => cli.cfg.b_screen = next_val(&mut args, "--b-screen")?,
            "--c-flow" => cli.cfg.c_flow = next_val(&mut args, "--c-flow")?,
            "--seed-i" => cli.cfg.seed_i = next_val(&mut args, "--seed-i")?,
            "--source-power" => cli.cfg.source_power = next_val(&mut args, "--source-power")?,
            "--emit-draw" => cli.cfg.emit_draw = next_val(&mut args, "--emit-draw")?,
            "--rays-per-tick" => cli.cfg.rays_per_tick = next_val(&mut args, "--rays-per-tick")?,
            "--absorption" => cli.cfg.absorption_rate = next_val(&mut args, "--absorption")?,
            "--deep-absorption" => cli.cfg.deep_absorption_rate = next_val(&mut args, "--deep-absorption")?,
            "--u-sink-factor" => cli.cfg.u_sink_factor = next_val(&mut args, "--u-sink-factor")?,
            "--packet-decay" => cli.cfg.packet_decay = next_val(&mut args, "--packet-decay")?,
            "--i-active" => cli.cfg.i_active = next_val(&mut args, "--i-active")?,
            "--pll-gain" => cli.cfg.pll_gain = next_val(&mut args, "--pll-gain")?,
            "--neighbor-sync" => cli.cfg.neighbor_sync = next_val(&mut args, "--neighbor-sync")?,
            "--coh-threshold" => cli.cfg.coh_threshold = next_val(&mut args, "--coh-threshold")?,
            "--hub-spacing" => cli.cfg.hub_spacing = next_val(&mut args, "--hub-spacing")?,
            "--out" => cli.out_png = Some(next_val(&mut args, "--out")?),
            "--csv" => cli.csv = Some(next_val(&mut args, "--csv")?),
            "--hub-csv" => cli.hub_csv = Some(next_val(&mut args, "--hub-csv")?),
            "--radial-csv" => cli.radial_csv = Some(next_val(&mut args, "--radial-csv")?),
            "--snap-dir" => cli.snap_dir = Some(next_val(&mut args, "--snap-dir")?),
            "--snap-step" => cli.snap_step = next_val(&mut args, "--snap-step")?,
            "--no-output" => {
                cli.out_png = None;
                cli.csv = None;
                cli.hub_csv = None;
                cli.radial_csv = None;
            }
            other => return Err(format!("unknown argument: {other} (use --help)")),
        }
    }
    cli.cfg.validate()?;
    if cli.snap_step == 0 {
        return Err("--snap-step must be > 0".into());
    }
    Ok(Some(cli))
}

fn say(line: &str) -> Result<(), String> {
    let mut so = std::io::stdout().lock();
    match writeln!(so, "{line}") {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => std::process::exit(0),
        Err(e) => Err(format!("stdout write failed: {e}")),
    }
}

fn format_report(sim: &Sim, s: &Stats) -> String {
    let mut ord_h = 0.0;
    let mut nh = 0usize;
    let mut ord_out = 0.0;
    let mut nout = 0usize;
    for i in 0..sim.intelligence.len() {
        if sim.intelligence[i] > sim.cfg.i_active {
            if sim.u_pot[i] >= sim.cfg.u_horizon() {
                ord_h += sim.phase_order[i];
                nh += 1;
            } else {
                ord_out += sim.phase_order[i];
                nout += 1;
            }
        }
    }
    let ph = if nh > 0 { ord_h / nh as f64 } else { 0.0 };
    let po = if nout > 0 { ord_out / nout as f64 } else { 0.0 };
    format!(
        "t={:3} I_grid={:9.0} I_pkt={:7.0} active={:6} hubs={:2} dom50={:2} horizons={:2} (h_cells={:6}, surf={:5}) desync={:6} coherent={:6} bounds={:6} front_r={:5.1}(ct={:5.1}) phase_ord={:.2}/{:.2} mean_Rh={:.2}",
        sim.tick,
        s.total_i,
        s.packet_w,
        s.active,
        s.n_hubs,
        s.owner_domains,
        s.active_horizons,
        s.horizon_cells,
        s.surface_cells,
        s.desync_cells,
        s.coherent_cells,
        s.boundary_pairs,
        s.front_radius,
        s.causal_radius,
        ph,
        po,
        s.mean_r_h
    )
}

fn cell_rgb(sim: &Sim, i: usize, i_override: Option<f64>) -> [u8; 3] {
    let fl = sim.flags[i];
    let iv = i_override.unwrap_or(sim.intelligence[i]);
    let v = (iv / 140.0).sqrt().clamp(0.0, 1.0);
    if fl & FLAG_SURFACE != 0 {
        return [255, 235, 120];
    }
    if fl & FLAG_HORIZON != 0 {
        return [(200.0 + 50.0 * v) as u8, (45.0 + 90.0 * v) as u8, 35];
    }
    if fl & FLAG_BOUNDARY != 0 {
        return [60, 235, 130];
    }
    if fl & FLAG_DESYNC != 0 {
        return [(95.0 + 80.0 * v) as u8, 50, (170.0 + 80.0 * v) as u8];
    }
    if iv > sim.cfg.i_active {
        return [30, (120.0 + 120.0 * v) as u8, (170.0 + 80.0 * v) as u8];
    }
    [8, (14.0 + 30.0 * v) as u8, (28.0 + 50.0 * v) as u8]
}

fn render_png(sim: &Sim, path: &str) -> std::io::Result<()> {
    let n = sim.n();
    let scale = 3usize;
    let gap = 2usize;
    let base_w = 2 * n + gap;
    let base_h = n;
    let mut base = vec![0u8; base_w * base_h * 3];

    for y in 0..n {
        for x in 0..n {
            let i_s = sim.idx(x, y, n / 2);
            let p1 = (x + y * base_w) * 3;
            base[p1..p1 + 3].copy_from_slice(&cell_rgb(sim, i_s, None));

            let mut best_i: f64 = -1.0;
            let mut best_cell = sim.idx(x, y, 0);
            let mut surf_cnt = 0usize;
            for z in 0..n {
                let j = sim.idx(x, y, z);
                if sim.flags[j] & FLAG_SURFACE != 0 {
                    surf_cnt += 1;
                }
                if sim.intelligence[j] > best_i {
                    best_i = sim.intelligence[j];
                    best_cell = j;
                }
            }
            let p2 = (n + gap + x + y * base_w) * 3;
            let mut c = cell_rgb(sim, best_cell, Some(best_i.max(0.0)));
            if surf_cnt > 0 {
                let w = (0.2 + 0.04 * surf_cnt as f64).min(0.6);
                c[0] = (c[0] as f64 * (1.0 - w) + 255.0 * w) as u8;
                c[1] = (c[1] as f64 * (1.0 - w) + 235.0 * w) as u8;
                c[2] = (c[2] as f64 * (1.0 - w) + 120.0 * w) as u8;
            }
            base[p2..p2 + 3].copy_from_slice(&c);
        }
    }

    let width = base_w * scale;
    let height = base_h * scale;
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let sy = y / scale;
        for x in 0..width {
            let si = ((x / scale) + sy * base_w) * 3;
            let di = (x + y * width) * 3;
            rgb[di..di + 3].copy_from_slice(&base[si..si + 3]);
        }
    }
    write_png_rgb(path, width as u32, height as u32, &rgb)
}

fn log_linear_fit(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let pts: Vec<(f64, f64)> = points
        .iter()
        .filter(|(m, r)| *m > 0.0 && *r > 0.0)
        .map(|(m, r)| (m.ln(), r.ln()))
        .collect();
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (x, y) in pts {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    if sxx < 1e-12 {
        return None;
    }
    let slope = sxy / sxx;
    let r2 = if syy > 1e-12 { (sxy * sxy) / (sxx * syy) } else { 1.0 };
    Some((slope, r2))
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };
    let cfg = cli.cfg.clone();
    say(&format!(
        "CLCDH v3 | size={} c={} G_pot={} c_flow={} rho_crit={:.3} tau_cross={:.2} b_screen={}",
        cfg.grid_size,
        cfg.c,
        cfg.g_pot,
        cfg.c_flow,
        cfg.rho_crit(),
        cfg.tau_cross(),
        cfg.b_screen
    ))?;

    let mut sim = Sim::new(cfg.clone()).map_err(|e| format!("sim init failed: {e}"))?;
    let mut times = Vec::new();
    let mut hub_rows = Vec::new();

    if let Some(dir) = &cli.snap_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {dir}: {e}"))?;
    }

    sim.refresh_diagnostics();
    let s0 = sim.stats();
    say(&format_report(&sim, &s0))?;
    if let Some(dir) = &cli.snap_dir {
        let p = format!("{dir}/frame_{:04}.png", sim.tick);
        render_png(&sim, &p).map_err(|e| format!("write {p}: {e}"))?;
    }
    times.push((sim.tick, s0));
    hub_rows.push((sim.tick, sim.hubs.clone()));

    for _ in 0..cfg.ticks {
        sim.step();
        if sim.tick % 10 == 0 || sim.tick % cli.snap_step == 0 || sim.tick == cfg.ticks {
            sim.refresh_diagnostics();
            let s = sim.stats();
            say(&format_report(&sim, &s))?;
            if let Some(dir) = &cli.snap_dir {
                let p = format!("{dir}/frame_{:04}.png", sim.tick);
                render_png(&sim, &p).map_err(|e| format!("write {p}: {e}"))?;
            }
            times.push((sim.tick, s));
            hub_rows.push((sim.tick, sim.hubs.clone()));
        }
    }
    sim.refresh_diagnostics();
    let s = sim.stats();

    say(&format!(
        "\nActive partition check: {} horizon + {} desync + {} coherent = {} (active = {})",
        s.horizon_cells, s.desync_cells, s.coherent_cells, s.horizon_cells + s.desync_cells + s.coherent_cells, s.active
    ))?;
    say(&format!("Ledger relative residuals: combined={:.2e}, grid_only={:.2e}", sim.ledger_relative_residual(), sim.grid_ledger_residual()))?;
    say(&format!(
        "Max packet step speed: {:.6} (c = {}) | live packets: {} | owner domains (>=50 cells): {}",
        sim.max_packet_step_speed(), sim.cfg.c, sim.packets().len(), s.owner_domains
    ))?;

    let scale_pts: Vec<(f64, f64)> = sim
        .hubs
        .iter()
        .filter(|h| h.active_horizon && h.mass_enc > 0.0)
        .map(|h| (h.mass_enc, h.r_h))
        .collect();
    if let Some((slope, r2)) = log_linear_fit(&scale_pts) {
        say(&format!(
            "Empirical power-law fit R_H vs M(<R_H) over {} measured horizons: exponent={:.3}, R^2={:.4} (measured, not imposed)",
            scale_pts.len(), slope, r2
        ))?;
    } else {
        say("Insufficient active horizons for a log-log scaling fit")?;
    }

    let h1_pos = sim.hubs[0].pos;
    let h1_rh = sim.hubs[0].r_h;
    if sim.hubs[0].active_horizon {
        let esc_in = sim.escape_fraction(h1_pos, 0.75 * h1_rh, 1.05 * h1_rh, 128, 180);
        let esc_out = sim.escape_fraction(h1_pos, 1.15 * h1_rh, 1.6 * h1_rh + 3.0, 128, 180);
        let esc_flat = sim.escape_fraction_flat(h1_pos, 0.75 * h1_rh, 1.05 * h1_rh, 128, 180);
        say(&format!(
            "Primary hub horizon escape check (R_H={:.2}): inside_escape={:.3}, outside_escape={:.3}, no_flow_control={:.3}",
            h1_rh, esc_in, esc_out, esc_flat
        ))?;
    }

    for h in sim.hubs.iter().take(12) {
        say(&format!(
            "  hub {:2} pos=({:5.1},{:5.1},{:5.1}) M(<R_H)={:8.0} R_H={:5.2}+/-{:.2} closure={:.2} active={} clock_mult={:.3}",
            h.id, h.pos[0], h.pos[1], h.pos[2], h.mass_enc, h.r_h, h.r_h_std, h.closure_frac, h.active_horizon, h.clock_mult
        ))?;
    }
    if sim.hubs.len() > 12 {
        say(&format!("  ... {} more hubs in hub CSV", sim.hubs.len() - 12))?;
    }

    let bins: Vec<RadialBin> = radial_profile(&sim, h1_pos, 2.0, (sim.n() as f64) / 2.0);
    let inner_pts: Vec<(f64, f64)> = bins
        .iter()
        .filter(|b| b.r_mid >= 1.0 && b.r_mid <= 11.0 && b.mean_i > 0.0)
        .map(|b| (b.r_mid, b.mean_i))
        .collect();
    if let Some((slope, r2)) = log_linear_fit(&inner_pts) {
        say(&format!(
            "Radial I fall-off around hub 1 over r in [1,11] cells: power-law exponent={:.3}, R^2={:.4}",
            slope, r2
        ))?;
    }

    if let Some(p) = &cli.csv {
        write_timeseries(p, &times).map_err(|e| format!("write {p}: {e}"))?;
        say(&format!("Wrote {p}"))?;
    }
    if let Some(p) = &cli.hub_csv {
        write_hubs(p, &hub_rows).map_err(|e| format!("write {p}: {e}"))?;
        say(&format!("Wrote {p}"))?;
    }
    if let Some(p) = &cli.radial_csv {
        write_radial(p, &bins).map_err(|e| format!("write {p}: {e}"))?;
        say(&format!("Wrote {p}"))?;
    }
    if let Some(p) = &cli.out_png {
        render_png(&sim, p).map_err(|e| format!("write {p}: {e}"))?;
        say(&format!("Wrote {p} (left: equatorial slice z=N/2, right: max-I projection with isosurface overlay)"))?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}
