use crate::sim::{Hub, Sim, Stats};
use std::fs::File;
use std::io::{self, BufWriter, Write};

pub fn write_timeseries(path: &str, rows: &[(u64, Stats)]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "t,total_i,packet_w,active,n_hubs,owner_domains,active_horizons,horizon_cells,surface_cells,desync_cells,coherent_cells,boundary_cells,boundary_pairs,front_radius,causal_radius,mean_r_h,mean_mass"
    )?;
    for (t, s) in rows {
        let cols = [
            t.to_string(),
            format!("{:.3}", s.total_i),
            format!("{:.3}", s.packet_w),
            s.active.to_string(),
            s.n_hubs.to_string(),
            s.owner_domains.to_string(),
            s.active_horizons.to_string(),
            s.horizon_cells.to_string(),
            s.surface_cells.to_string(),
            s.desync_cells.to_string(),
            s.coherent_cells.to_string(),
            s.boundary_cells.to_string(),
            s.boundary_pairs.to_string(),
            format!("{:.3}", s.front_radius),
            format!("{:.3}", s.causal_radius),
            format!("{:.3}", s.mean_r_h),
            format!("{:.1}", s.mean_mass),
        ];
        writeln!(w, "{}", cols.join(","))?;
    }
    w.flush()
}

pub fn write_hubs(path: &str, rows: &[(u64, Vec<Hub>)]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "t,hub_id,px,py,pz,birth_time,clock_mult,last_draw,mass_enc,r_h,r_h_std,closure_frac,rho_avg,tau_clock,active_horizon,owned_cells"
    )?;
    for (t, hubs) in rows {
        for h in hubs {
            let cols = [
                t.to_string(),
                h.id.to_string(),
                format!("{:.1}", h.pos[0]),
                format!("{:.1}", h.pos[1]),
                format!("{:.1}", h.pos[2]),
                format!("{:.1}", h.birth_time),
                format!("{:.4}", h.clock_mult),
                format!("{:.2}", h.last_draw),
                format!("{:.1}", h.mass_enc),
                format!("{:.3}", h.r_h),
                format!("{:.3}", h.r_h_std),
                format!("{:.3}", h.closure_frac),
                format!("{:.2}", h.rho_avg),
                format!("{:.3}", h.tau_clock),
                h.active_horizon.to_string(),
                h.owned_cells.to_string(),
            ];
            writeln!(w, "{}", cols.join(","))?;
        }
    }
    w.flush()
}

#[derive(Clone, Debug)]
pub struct RadialBin {
    pub r_mid: f64,
    pub count: usize,
    pub mean_i: f64,
    pub mean_u: f64,
    pub phase_order: f64,
}

pub fn radial_profile(sim: &Sim, center: [f64; 3], bin_width: f64, max_r: f64) -> Vec<RadialBin> {
    let nbins = (max_r / bin_width).ceil() as usize;
    let mut sum_i = vec![0.0; nbins];
    let mut sum_u = vec![0.0; nbins];
    let mut sum_cos = vec![0.0; nbins];
    let mut sum_sin = vec![0.0; nbins];
    let mut counts = vec![0usize; nbins];

    for i in 0..sim.intelligence.len() {
        let (x, y, z) = sim.coords(i);
        let r = ((x as f64 - center[0]).powi(2)
            + (y as f64 - center[1]).powi(2)
            + (z as f64 - center[2]).powi(2))
        .sqrt();
        let b = (r / bin_width) as usize;
        if b < nbins {
            sum_i[b] += sim.intelligence[i];
            sum_u[b] += sim.u_pot[i];
            sum_cos[b] += sim.phase[i].cos();
            sum_sin[b] += sim.phase[i].sin();
            counts[b] += 1;
        }
    }

    let mut out = Vec::with_capacity(nbins);
    for b in 0..nbins {
        let c = counts[b].max(1) as f64;
        out.push(RadialBin {
            r_mid: (b as f64 + 0.5) * bin_width,
            count: counts[b],
            mean_i: if counts[b] > 0 { sum_i[b] / c } else { 0.0 },
            mean_u: if counts[b] > 0 { sum_u[b] / c } else { 0.0 },
            phase_order: ((sum_cos[b] / c).powi(2) + (sum_sin[b] / c).powi(2)).sqrt(),
        });
    }
    out
}

pub fn write_radial(path: &str, bins: &[RadialBin]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "r_mid,count,mean_i,mean_u,phase_order")?;
    for b in bins {
        writeln!(
            w,
            "{:.2},{},{:.4},{:.5},{:.4}",
            b.r_mid, b.count, b.mean_i, b.mean_u, b.phase_order
        )?;
    }
    w.flush()
}
