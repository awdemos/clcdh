const MIN_GRID: usize = 32;
const MAX_GRID: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub grid_size: usize,
    pub ticks: u64,
    pub c: f64,
    pub r_coord: f64,
    pub rho_crit: Option<f64>,
    pub tau_0: f64,
    pub i_ref: f64,
    pub i_carry: f64,
    pub growth_rate: f64,
    pub decay: f64,
    pub diffusion: f64,
    pub g_pot: f64,
    pub b_screen: f64,
    pub c_flow: f64,
    pub seed_i: f64,
    pub source_power: f64,
    pub emit_draw: f64,
    pub rays_per_tick: u32,
    pub absorption_rate: f64,
    pub packet_decay: f64,
    pub u_sink_factor: f64,
    pub deep_absorption_rate: f64,
    pub pll_gain: f64,
    pub neighbor_sync: f64,
    pub coh_threshold: f64,
    pub i_active: f64,
    pub hub_spacing: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            grid_size: 80,
            ticks: 120,
            c: 1.0,
            r_coord: 3.0,
            rho_crit: None,
            tau_0: 12.0,
            i_ref: 9.0,
            i_carry: 135.0,
            growth_rate: 0.14,
            decay: 0.02,
            diffusion: 0.12,
            g_pot: 0.3,
            b_screen: 0.005,
            c_flow: 0.25,
            seed_i: 80.0,
            source_power: 0.0,
            emit_draw: 0.02,
            rays_per_tick: 48,
            absorption_rate: 0.08,
            packet_decay: 0.003,
            u_sink_factor: 2.5,
            deep_absorption_rate: 0.4,
            pll_gain: 0.5,
            neighbor_sync: 0.25,
            coh_threshold: 0.75,
            i_active: 0.5,
            hub_spacing: 12.0,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !(MIN_GRID..=MAX_GRID).contains(&self.grid_size) {
            return Err(format!(
                "--size must be between {MIN_GRID} and {MAX_GRID} (got {})",
                self.grid_size
            ));
        }
        let _ = self
            .grid_size
            .checked_mul(self.grid_size)
            .and_then(|v| v.checked_mul(self.grid_size))
            .ok_or("grid volume overflow")?;
        check_range("--c", self.c, 0.25, 8.0)?;
        check_positive("--r-coord", self.r_coord)?;
        if let Some(rc) = self.rho_crit {
            check_positive("--rho-crit", rc)?;
        }
        check_positive("--tau-0", self.tau_0)?;
        check_positive("--i-ref", self.i_ref)?;
        check_positive("--i-carry", self.i_carry)?;
        check_range("--growth-rate", self.growth_rate, 0.0, 1.0)?;
        check_range("--decay", self.decay, 1e-6, 1.0)?;
        check_range("--diffusion", self.diffusion, 0.0, 0.16)?;
        check_positive("--g-eff / --g-pot", self.g_pot)?;
        if !self.b_screen.is_finite() || self.b_screen < 0.0 {
            return Err("--b-screen must be finite and >= 0".into());
        }
        check_positive("--c-flow", self.c_flow)?;
        check_positive("--seed-i", self.seed_i)?;
        check_range("--source-power", self.source_power, 0.0, 1e9)?;
        check_range("--emit-draw", self.emit_draw, 0.0, 0.5)?;
        if self.rays_per_tick == 0 || self.rays_per_tick > 4096 {
            return Err("--rays-per-tick must be between 1 and 4096".into());
        }
        check_range("--absorption", self.absorption_rate, 0.0, 1.0)?;
        check_range("--packet-decay", self.packet_decay, 0.0, 1.0)?;
        check_positive("--u-sink-factor", self.u_sink_factor)?;
        if self.u_sink_factor <= 1.0 {
            return Err("--u-sink-factor must be > 1.0".into());
        }
        check_range("--deep-absorption", self.deep_absorption_rate, 0.0, 1.0)?;
        check_range("--pll-gain", self.pll_gain, 0.0, 2.0)?;
        check_range("--neighbor-sync", self.neighbor_sync, 0.0, 1.0)?;
        check_range("--coh-threshold", self.coh_threshold, 0.0, 1.0)?;
        check_range("--i-active", self.i_active, 1e-6, 1000.0)?;
        check_range("--hub-spacing", self.hub_spacing, 4.0, 32.0)?;
        Ok(())
    }

    pub fn tau_cross(&self) -> f64 {
        2.0 * self.r_coord / self.c
    }

    pub fn i_crit(&self) -> f64 {
        (self.i_ref * (self.tau_0 / self.tau_cross() - 1.0)).max(1.0)
    }

    pub fn rho_crit(&self) -> f64 {
        match self.rho_crit {
            Some(v) => v,
            None => self.i_crit() / self.tau_cross(),
        }
    }

    pub fn i_nucleate(&self) -> f64 {
        self.rho_crit() * self.tau_cross()
    }

    pub fn u_horizon(&self) -> f64 {
        (self.c / self.c_flow).powi(2)
    }

    pub fn omega_base(&self) -> f64 {
        TWO_PI / self.tau_0
    }

    pub fn local_tau(&self, intelligence: f64) -> f64 {
        self.tau_0 / (1.0 + intelligence / self.i_ref)
    }

    pub fn metric_stride(&self) -> u64 {
        (1.0 / self.c).ceil().max(1.0) as u64
    }

    pub fn phase_stride(&self) -> u64 {
        (2.0 / self.c).ceil().max(1.0) as u64
    }

    pub fn nucleation_stride(&self) -> u64 {
        (3.0 / self.c).ceil().max(1.0) as u64
    }
}

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

fn check_positive(name: &str, v: f64) -> Result<(), String> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{name} must be finite and > 0 (got {v})"));
    }
    Ok(())
}

fn check_range(name: &str, v: f64, lo: f64, hi: f64) -> Result<(), String> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(format!("{name} must be finite in [{lo}, {hi}] (got {v})"));
    }
    Ok(())
}
