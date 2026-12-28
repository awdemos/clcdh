use crate::config::Config;

pub const FLAG_HORIZON: u8 = 1;
pub const FLAG_SURFACE: u8 = 2;
pub const FLAG_DESYNC: u8 = 4;
pub const FLAG_BOUNDARY: u8 = 8;

const MAX_PACKETS: usize = 1_000_000;
const MAX_HUBS_SAFETY: usize = 512;
const ISO_DIRECTIONS: usize = 32;
const R_SCAN_MAX: f64 = 34.0;
const CREDIT_DECAY: f64 = 0.94;
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
const PI: f64 = std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Hub {
    pub id: u32,
    pub pos: [f64; 3],
    pub birth_time: f64,
    pub clock_mult: f64,
    pub omega_hub: f64,
    pub phase: f64,
    pub last_draw: f64,
    pub mass_enc: f64,
    pub r_h: f64,
    pub r_h_std: f64,
    pub closure_frac: f64,
    pub core_i: f64,
    pub tau_clock: f64,
    pub rho_avg: f64,
    pub active_horizon: bool,
    pub owned_cells: usize,
    rng_state: u64,
    src_cells: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Packet {
    pub pos: [f64; 3],
    pub dir: [f64; 3],
    pub payload: f64,
    pub phase_emit: f64,
    pub t_emit: f64,
    pub source_hub: u32,
    rng_state: u64,
}

impl Packet {
    fn rand_f64(&mut self) -> f64 {
        self.rng_state = xorshift(self.rng_state);
        (self.rng_state >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn xorshift(mut x: u64) -> u64 {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn kahan_add(sum: &mut f64, comp: &mut f64, delta: f64) {
    let y = delta - *comp;
    let t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ledger {
    pub seed_i: f64,
    pub source_added: f64,
    pub feedback_net: f64,
    pub decay_lost: f64,
    pub packet_decay_lost: f64,
    pub boundary_escape: f64,
    pub drawn_to_packets: f64,
    pub absorbed_to_i: f64,
}

pub struct Sim {
    pub cfg: Config,
    pub size: usize,
    pub intelligence: Vec<f64>,
    pub u_pot: Vec<f64>,
    pub phase: Vec<f64>,
    pub phase_order: Vec<f64>,
    pub owner: Vec<u32>,
    pub flags: Vec<u8>,
    pub boundary_pairs: usize,
    pub hubs: Vec<Hub>,
    pub tick: u64,
    pub time: f64,
    pub ledger: Ledger,
    ledger_comp: [f64; 7],
    u_next: Vec<f64>,
    i_next: Vec<f64>,
    sin_buf: Vec<f64>,
    cos_buf: Vec<f64>,
    flow: Vec<[f64; 3]>,
    cred_a: Vec<f64>,
    cred_b: Vec<f64>,
    owner_b: Vec<u32>,
    site_taken: Vec<bool>,
    lattice_sites: Vec<(usize, [f64; 3])>,
    packets: Vec<Packet>,
    iso_dirs: Vec<[f64; 3]>,
    max_packet_step: f64,
}

impl Sim {
    pub fn new(cfg: Config) -> Result<Self, String> {
        cfg.validate()?;
        let n = cfg.grid_size;
        let total = n * n * n;
        let c0 = (n / 2) as f64;
        let lattice_sites = build_lattice_sites(n, cfg.hub_spacing);
        let seed_idx = lattice_sites
            .iter()
            .position(|(_, pos)| pos[0] == c0 && pos[1] == c0 && pos[2] == c0)
            .expect("origin lattice site exists inside grid");
        let seed_pos = lattice_sites[seed_idx].1;
        let seed_cell = lattice_sites[seed_idx].0;

        let mut intelligence = vec![0.0; total];
        for dz in -2isize..=2 {
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    if dx * dx + dy * dy + dz * dz <= 4 {
                        let xx = (seed_pos[0] as isize + dx) as usize;
                        let yy = (seed_pos[1] as isize + dy) as usize;
                        let zz = (seed_pos[2] as isize + dz) as usize;
                        intelligence[xx + n * (yy + n * zz)] = cfg.seed_i;
                    }
                }
            }
        }
        let mut site_taken = vec![false; lattice_sites.len()];
        site_taken[seed_idx] = true;

        let seed_hub = Hub {
            id: 1,
            pos: seed_pos,
            birth_time: 0.0,
            clock_mult: 1.0,
            omega_hub: cfg.omega_base(),
            phase: 0.0,
            last_draw: 0.0,
            mass_enc: 0.0,
            r_h: 0.0,
            r_h_std: 0.0,
            closure_frac: 0.0,
            core_i: cfg.seed_i,
            tau_clock: cfg.local_tau(cfg.seed_i),
            rho_avg: 0.0,
            active_horizon: false,
            owned_cells: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            src_cells: build_source_cells(n, seed_cell),
        };

        let mut iso_dirs = Vec::with_capacity(ISO_DIRECTIONS);
        let golden_angle = PI * (3.0 - 5.0f64.sqrt());
        for i in 0..ISO_DIRECTIONS {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / ISO_DIRECTIONS as f64;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = i as f64 * golden_angle;
            iso_dirs.push([r * theta.cos(), y, r * theta.sin()]);
        }

        let seed_total = intelligence.iter().sum();
        let mut sim = Self {
            cfg,
            size: n,
            intelligence,
            u_pot: vec![0.0; total],
            u_next: vec![0.0; total],
            phase: vec![0.0; total],
            phase_order: vec![1.0; total],
            owner: vec![1u32; total],
            flags: vec![0; total],
            boundary_pairs: 0,
            hubs: vec![seed_hub],
            tick: 0,
            time: 0.0,
            ledger: Ledger {
                seed_i: seed_total,
                ..Ledger::default()
            },
            ledger_comp: [0.0; 7],
            i_next: vec![0.0; total],
            sin_buf: vec![0.0; total],
            cos_buf: vec![0.0; total],
            flow: vec![[0.0; 3]; total],
            cred_a: vec![0.0; total],
            cred_b: vec![0.0; total],
            owner_b: vec![0; total],
            site_taken,
            lattice_sites,
            packets: Vec::new(),
            iso_dirs,
            max_packet_step: 0.0,
        };
        for _ in 0..50 {
            sim.relax_potential();
        }
        sim.recompute_flow();
        sim.refresh_diagnostics();
        Ok(sim)
    }

    pub fn n(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.size * (y + self.size * z)
    }

    pub fn coords(&self, i: usize) -> (usize, usize, usize) {
        let n = self.size;
        (i % n, (i / n) % n, i / (n * n))
    }

    pub fn packets(&self) -> &[Packet] {
        &self.packets
    }

    pub fn grid_i_sum(&self) -> f64 {
        self.intelligence.iter().sum()
    }

    pub fn packet_payload_sum(&self) -> f64 {
        self.packets.iter().map(|p| p.payload).sum()
    }

    pub fn ledger_relative_residual(&self) -> f64 {
        let l = self.ledger;
        let actual = self.grid_i_sum() + self.packet_payload_sum();
        let expected = l.seed_i + l.source_added + l.feedback_net - l.decay_lost - l.packet_decay_lost - l.boundary_escape;
        (actual - expected).abs() / expected.abs().max(1.0)
    }

    pub fn grid_ledger_residual(&self) -> f64 {
        let l = self.ledger;
        let expected_grid = l.seed_i + l.source_added + l.feedback_net + l.absorbed_to_i - l.drawn_to_packets - l.decay_lost;
        (self.grid_i_sum() - expected_grid).abs() / expected_grid.abs().max(1.0)
    }

    fn landscape(&self, x: f64, y: f64, z: f64) -> f64 {
        let c0 = (self.size / 2) as f64;
        let (dx, dy, dz) = (x - c0, y - c0, z - c0);
        let bump = (0.16 * dx).cos() * (0.16 * dy).cos() * (0.16 * dz).cos();
        self.cfg.i_carry * (0.10 + 1.45 * bump.max(0.0).powi(2))
    }

    fn diffuse_intelligence(&mut self) {
        let d = self.cfg.diffusion;
        if d <= 0.0 {
            return;
        }
        let n = self.size;
        for z in 0..n {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(n - 1);
            for y in 0..n {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(n - 1);
                for x in 0..n {
                    let i = self.idx(x, y, z);
                    let iv = self.intelligence[i];
                    let sum = self.intelligence[self.idx(xm_idx(x), y, z)]
                        + self.intelligence[self.idx(xp_idx(x, n), y, z)]
                        + self.intelligence[self.idx(x, ym, z)]
                        + self.intelligence[self.idx(x, yp, z)]
                        + self.intelligence[self.idx(x, y, zm)]
                        + self.intelligence[self.idx(x, y, zp)];
                    self.i_next[i] = (iv + d * (sum - 6.0 * iv)).max(0.0);
                }
            }
        }
        std::mem::swap(&mut self.intelligence, &mut self.i_next);
    }

    fn relax_potential(&mut self) {
        let n = self.size;
        for z in 0..n {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(n - 1);
            for y in 0..n {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(n - 1);
                for x in 0..n {
                    let i = self.idx(x, y, z);
                    let sum = self.u_pot[self.idx(xm_idx(x), y, z)]
                        + self.u_pot[self.idx(xp_idx(x, n), y, z)]
                        + self.u_pot[self.idx(x, ym, z)]
                        + self.u_pot[self.idx(x, yp, z)]
                        + self.u_pot[self.idx(x, y, zm)]
                        + self.u_pot[self.idx(x, y, zp)];
                    self.u_next[i] = (sum + self.cfg.g_pot * self.intelligence[i]) / (6.0 + self.cfg.b_screen);
                }
            }
        }
        std::mem::swap(&mut self.u_pot, &mut self.u_next);
    }

    pub fn recompute_flow(&mut self) {
        let n = self.size;
        let nn = n * n;
        let c_flow = self.cfg.c_flow;
        self.flow.fill([0.0; 3]);
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                let base = n * (y + n * z) + 1;
                for dx in 0..(n - 2) {
                    let i = base + dx;
                    let gx = 0.5 * (self.u_pot[i + 1] - self.u_pot[i - 1]);
                    let gy = 0.5 * (self.u_pot[i + n] - self.u_pot[i - n]);
                    let gz = 0.5 * (self.u_pot[i + nn] - self.u_pot[i - nn]);
                    let mag = (gx * gx + gy * gy + gz * gz).sqrt();
                    if mag > 1e-15 {
                        let u = self.u_pot[i].max(0.0);
                        let speed = c_flow * u.sqrt();
                        self.flow[i] = [speed * gx / mag, speed * gy / mag, speed * gz / mag];
                    }
                }
            }
        }
    }

    fn couple_neighbor_phases(&mut self) {
        let n = self.size;
        let nn = n * n;
        let k = self.cfg.neighbor_sync;
        if k <= 0.0 {
            return;
        }
        let total = n * n * n;
        for i in 0..total {
            self.sin_buf[i] = self.phase[i].sin();
            self.cos_buf[i] = self.phase[i].cos();
        }
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                let base = n * (y + n * z) + 1;
                for dx in 0..(n - 2) {
                    let i = base + dx;
                    let s_i = self.sin_buf[i];
                    let c_i = self.cos_buf[i];
                    let pull = self.sin_buf[i - 1] * c_i - self.cos_buf[i - 1] * s_i
                        + self.sin_buf[i + 1] * c_i - self.cos_buf[i + 1] * s_i
                        + self.sin_buf[i - n] * c_i - self.cos_buf[i - n] * s_i
                        + self.sin_buf[i + n] * c_i - self.cos_buf[i + n] * s_i
                        + self.sin_buf[i - nn] * c_i - self.cos_buf[i - nn] * s_i
                        + self.sin_buf[i + nn] * c_i - self.cos_buf[i + nn] * s_i;
                    self.u_next[i] = wrap_2pi(self.phase[i] + k * pull);
                }
            }
        }
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                let base = n * (y + n * z) + 1;
                for dx in 0..(n - 2) {
                    let i = base + dx;
                    self.phase[i] = self.u_next[i];
                }
            }
        }
    }

    fn credit_in(&mut self, ci: usize, src_hub: u32, amount: f64) {
        if src_hub == self.owner[ci] {
            self.cred_a[ci] += amount;
        } else if src_hub == self.owner_b[ci] {
            self.cred_b[ci] += amount;
        } else {
            self.owner_b[ci] = src_hub;
            self.cred_b[ci] = amount;
        }
        if self.cred_b[ci] > self.cred_a[ci] {
            std::mem::swap(&mut self.owner[ci], &mut self.owner_b[ci]);
            std::mem::swap(&mut self.cred_a[ci], &mut self.cred_b[ci]);
        }
    }

    fn absorb_into_cell(&mut self, ci: usize, payload: f64, phase_emit: f64, src_hub: u32) {
        self.intelligence[ci] += payload;
        kahan_add(&mut self.ledger.absorbed_to_i, &mut self.ledger_comp[4], payload);
        let err = wrap_pi(phase_emit - self.phase[ci]);
        self.phase[ci] = wrap_2pi(self.phase[ci] + self.cfg.pll_gain * err.sin());
        self.credit_in(ci, src_hub, payload);
    }

    pub fn step(&mut self) {
        self.step_packets();
        self.emit_from_hubs();

        let n = self.size;
        let decay_keep = 1.0 - self.cfg.decay;
        let g_rate = self.cfg.growth_rate;
        let omega_base = self.cfg.omega_base();
        let i_ref = self.cfg.i_ref;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = x + n * (y + n * z);
                    let iv = self.intelligence[i];
                    let feedback = if iv > 0.0 {
                        g_rate * iv * (1.0 - iv / self.landscape(x as f64, y as f64, z as f64))
                    } else {
                        0.0
                    };
                    let after_growth = (iv + feedback).max(0.0);
                    let after_decay = after_growth * decay_keep;
                    kahan_add(&mut self.ledger.feedback_net, &mut self.ledger_comp[1], after_growth - iv);
                    kahan_add(&mut self.ledger.decay_lost, &mut self.ledger_comp[0], after_growth - after_decay);
                    self.intelligence[i] = after_decay;

                    self.cred_a[i] *= CREDIT_DECAY;
                    self.cred_b[i] *= CREDIT_DECAY;
                    let omega = omega_base * (1.0 + self.intelligence[i] / i_ref);
                    self.phase[i] = wrap_2pi(self.phase[i] + omega);
                }
            }
        }

        let mstride = self.cfg.metric_stride();
        if self.tick % mstride == 0 {
            self.diffuse_intelligence();
            self.relax_potential();
            self.recompute_flow();
        }
        let pstride = self.cfg.phase_stride();
        if self.tick % pstride == 0 {
            self.couple_neighbor_phases();
        }

        for h in &mut self.hubs {
            h.phase = wrap_2pi(h.phase + h.omega_hub);
        }

        self.tick += 1;
        self.time = self.tick as f64;

        if self.tick % self.cfg.nucleation_stride() == 0 {
            self.nucleate_lattice_sites();
        }
    }

    fn step_packets(&mut self) {
        let n = self.size;
        let nf = n as f64;
        let c = self.cfg.c;
        let u_sink = self.cfg.u_horizon() * self.cfg.u_sink_factor;
        let base_abs = self.cfg.absorption_rate;
        let deep_abs = self.cfg.deep_absorption_rate;
        let p_decay_keep = 1.0 - self.cfg.packet_decay;

        let mut i = self.packets.len();
        while i > 0 {
            i -= 1;
            let p = &mut self.packets[i];
            let gx = p.pos[0].floor() as isize;
            let gy = p.pos[1].floor() as isize;
            let gz = p.pos[2].floor() as isize;
            if gx < 0 || gy < 0 || gz < 0 || (gx as usize) >= n || (gy as usize) >= n || (gz as usize) >= n {
                kahan_add(&mut self.ledger.boundary_escape, &mut self.ledger_comp[3], p.payload);
                self.packets.swap_remove(i);
                continue;
            }
            let ci = gx as usize + n * (gy as usize + n * gz as usize);
            let f = self.flow[ci];
            let vx = c * p.dir[0] + f[0];
            let vy = c * p.dir[1] + f[1];
            let vz = c * p.dir[2] + f[2];
            let speed = (vx * vx + vy * vy + vz * vz).sqrt();
            let scale = if speed > c { c / speed } else { 1.0 };
            let step_mag = speed * scale;
            if step_mag > self.max_packet_step {
                self.max_packet_step = step_mag;
            }
            p.pos[0] += vx * scale;
            p.pos[1] += vy * scale;
            p.pos[2] += vz * scale;

            let w_after = p.payload * p_decay_keep;
            kahan_add(&mut self.ledger.packet_decay_lost, &mut self.ledger_comp[2], p.payload - w_after);
            p.payload = w_after;

            let p_abs = if self.u_pot[ci] >= u_sink { deep_abs } else { base_abs };
            let draw = p.rand_f64();
            let out = p.pos[0] < 0.0 || p.pos[1] < 0.0 || p.pos[2] < 0.0 || p.pos[0] >= nf || p.pos[1] >= nf || p.pos[2] >= nf;
            if draw < p_abs || out {
                let pkt = self.packets.swap_remove(i);
                if out {
                    kahan_add(&mut self.ledger.boundary_escape, &mut self.ledger_comp[3], pkt.payload);
                } else {
                    self.absorb_into_cell(ci, pkt.payload, pkt.phase_emit, pkt.source_hub);
                }
            }
        }
    }

    fn emit_from_hubs(&mut self) {
        for hi in 0..self.hubs.len() {
            let src_cells = self.hubs[hi].src_cells.clone();
            let per_cell_inject = self.cfg.source_power / src_cells.len() as f64;
            for &ci in &src_cells {
                self.intelligence[ci] += per_cell_inject;
                kahan_add(&mut self.ledger.source_added, &mut self.ledger_comp[6], per_cell_inject);
            }
            let emit_draw = self.cfg.emit_draw;
            let mut draw_sum = 0.0;
            for &ci in &src_cells {
                let d = self.intelligence[ci] * emit_draw;
                self.intelligence[ci] -= d;
                draw_sum += d;
            }
            self.hubs[hi].last_draw = draw_sum;
            if draw_sum <= 0.0 {
                continue;
            }

            let rays = self.cfg.rays_per_tick as usize;
            let actual_rays = rays.min(MAX_PACKETS.saturating_sub(self.packets.len()));
            let per_ray = draw_sum / rays as f64;
            let emitted_payload = per_ray * actual_rays as f64;
            let leftover = draw_sum - emitted_payload;
            if leftover > 0.0 {
                let back = leftover / src_cells.len() as f64;
                for &ci in &src_cells {
                    self.intelligence[ci] += back;
                }
            }
            kahan_add(&mut self.ledger.drawn_to_packets, &mut self.ledger_comp[5], emitted_payload);

            let phase_emit = self.hubs[hi].phase;
            let hub_id = self.hubs[hi].id;
            let hub_pos = self.hubs[hi].pos;
            for _ in 0..actual_rays {
                let r1 = xorshift(self.hubs[hi].rng_state);
                let r2 = xorshift(r1);
                let r3 = xorshift(r2);
                self.hubs[hi].rng_state = r3;
                let u1 = (r1 >> 11) as f64 / (1u64 << 53) as f64;
                let u2 = (r2 >> 11) as f64 / (1u64 << 53) as f64;
                let z = 1.0 - 2.0 * u1;
                let rr = (1.0 - z * z).max(0.0).sqrt();
                let theta = TWO_PI * u2;
                self.packets.push(Packet {
                    pos: [hub_pos[0], hub_pos[1], hub_pos[2]],
                    dir: [rr * theta.cos(), z, rr * theta.sin()],
                    payload: per_ray,
                    phase_emit,
                    t_emit: self.time,
                    source_hub: hub_id,
                    rng_state: r3.max(1),
                });
            }
        }
    }

    fn regional_mean_i(&self, pos: [f64; 3]) -> f64 {
        let n = self.size as isize;
        let (x, y, z) = (pos[0] as isize, pos[1] as isize, pos[2] as isize);
        let mut sum = 0.0;
        let mut cnt = 0.0;
        for dz in -3isize..=3 {
            for dy in -3isize..=3 {
                for dx in -3isize..=3 {
                    if dx * dx + dy * dy + dz * dz > 9 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    let nz = z + dz;
                    if nx >= 0 && ny >= 0 && nz >= 0 && nx < n && ny < n && nz < n {
                        sum += self.intelligence[nx as usize + n as usize * (ny as usize + n as usize * nz as usize)];
                        cnt += 1.0;
                    }
                }
            }
        }
        if cnt > 0.0 { sum / cnt } else { 0.0 }
    }

    fn nucleate_lattice_sites(&mut self) {
        if self.hubs.len() >= MAX_HUBS_SAFETY {
            return;
        }
        let tau_cross = self.cfg.tau_cross();
        let rho_crit = self.cfg.rho_crit();
        for s in 0..self.lattice_sites.len() {
            if self.site_taken[s] {
                continue;
            }
            let (ci, pos) = self.lattice_sites[s];
            let sm = self.regional_mean_i(pos);
            if sm / tau_cross > rho_crit {
                self.site_taken[s] = true;
                let id = (self.hubs.len() + 1) as u32;
                let hash = ((s as f64) * 12.9898 + 0.7).sin() * 43758.5453;
                let frac = hash - hash.floor();
                let clock_mult = 0.95 + 0.1 * frac;
                let hub = Hub {
                    id,
                    pos,
                    birth_time: self.time,
                    clock_mult,
                    omega_hub: self.cfg.omega_base() * (1.0 + sm / self.cfg.i_ref) * clock_mult,
                    phase: self.phase[ci],
                    last_draw: 0.0,
                    mass_enc: 0.0,
                    r_h: 0.0,
                    r_h_std: 0.0,
                    closure_frac: 0.0,
                    core_i: sm,
                    tau_clock: self.cfg.local_tau(sm),
                    rho_avg: 0.0,
                    active_horizon: false,
                    owned_cells: 0,
                    rng_state: (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1),
                    src_cells: build_source_cells(self.size, ci),
                };
                self.hubs.push(hub);
                if self.hubs.len() >= MAX_HUBS_SAFETY {
                    break;
                }
            }
        }
    }

    pub fn refresh_diagnostics(&mut self) {
        self.flags.fill(0);
        let n = self.size;
        let nn = n * n;
        let u_h = self.cfg.u_horizon();
        let i_active = self.cfg.i_active;

        for i in 0..self.phase.len() {
            self.sin_buf[i] = self.phase[i].sin();
            self.cos_buf[i] = self.phase[i].cos();
        }

        let mut b_pairs = 0usize;
        let mut owned_counts = vec![0usize; self.hubs.len()];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = self.idx(x, y, z);
                    let u = self.u_pot[i];
                    if u >= u_h {
                        self.flags[i] |= FLAG_HORIZON;
                    }
                    if z >= 1 && z < n - 1 && y >= 1 && y < n - 1 && x >= 1 && x < n - 1 {
                        let gx = 0.5 * (self.u_pot[i + 1] - self.u_pot[i - 1]);
                        let gy = 0.5 * (self.u_pot[i + n] - self.u_pot[i - n]);
                        let gz = 0.5 * (self.u_pot[i + nn] - self.u_pot[i - nn]);
                        let gmag = (gx * gx + gy * gy + gz * gz).sqrt();
                        if (u - u_h).abs() <= (0.8 * gmag).max(1e-6) {
                            self.flags[i] |= FLAG_SURFACE;
                        }
                        if self.intelligence[i] > i_active {
                            let mc = (self.cos_buf[i - 1] + self.cos_buf[i + 1] + self.cos_buf[i - n] + self.cos_buf[i + n] + self.cos_buf[i - nn] + self.cos_buf[i + nn]) / 6.0;
                            let ms = (self.sin_buf[i - 1] + self.sin_buf[i + 1] + self.sin_buf[i - n] + self.sin_buf[i + n] + self.sin_buf[i - nn] + self.sin_buf[i + nn]) / 6.0;
                            let order = (mc * mc + ms * ms).sqrt();
                            self.phase_order[i] = order;
                            if u < u_h && order < self.cfg.coh_threshold {
                                self.flags[i] |= FLAG_DESYNC;
                            }
                        }
                    }

                    if self.intelligence[i] > i_active {
                        let o = self.owner[i] as usize;
                        if o >= 1 && o <= owned_counts.len() {
                            owned_counts[o - 1] += 1;
                        }
                        let mut is_b = false;
                        for (dx, dy, dz) in [(1isize, 0isize, 0isize), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)] {
                            let nx = x as isize + dx;
                            let ny = y as isize + dy;
                            let nz = z as isize + dz;
                            if nx < 0 || ny < 0 || nz < 0 || (nx as usize) >= n || (ny as usize) >= n || (nz as usize) >= n {
                                continue;
                            }
                            let j = nx as usize + n * (ny as usize + n * nz as usize);
                            if self.intelligence[j] > i_active && self.owner[j] != self.owner[i] {
                                is_b = true;
                                if dx > 0 || dy > 0 || dz > 0 {
                                    b_pairs += 1;
                                }
                            }
                        }
                        if is_b {
                            self.flags[i] |= FLAG_BOUNDARY;
                        }
                    }
                }
            }
        }
        self.boundary_pairs = b_pairs;
        for (h, c) in self.hubs.iter_mut().zip(owned_counts) {
            h.owned_cells = c;
        }

        for hi in 0..self.hubs.len() {
            self.measure_hub_horizon(hi);
        }
    }

    fn measure_hub_horizon(&mut self, hi: usize) {
        let n = self.size;
        let u_h = self.cfg.u_horizon();
        let pos = self.hubs[hi].pos;
        let hx0 = (pos[0].round() as isize).clamp(0, n as isize - 1) as usize;
        let hy0 = (pos[1].round() as isize).clamp(0, n as isize - 1) as usize;
        let hz0 = (pos[2].round() as isize).clamp(0, n as isize - 1) as usize;
        let center_u = self.u_pot[self.idx(hx0, hy0, hz0)];

        let mut crossings = Vec::new();
        if center_u >= u_h {
            for dir in &self.iso_dirs {
                let mut prev_s = 0.0;
                let mut prev_u = center_u;
                let mut last_cross: Option<f64> = None;
                let mut s = 0.25;
                while s <= R_SCAN_MAX {
                    let px = (pos[0] + dir[0] * s).round() as isize;
                    let py = (pos[1] + dir[1] * s).round() as isize;
                    let pz = (pos[2] + dir[2] * s).round() as isize;
                    if px < 0 || py < 0 || pz < 0 || (px as usize) >= n || (py as usize) >= n || (pz as usize) >= n {
                        break;
                    }
                    let u = self.u_pot[self.idx(px as usize, py as usize, pz as usize)];
                    if u < u_h && prev_u >= u_h {
                        let denom = prev_u - u;
                        let frac = if denom.abs() > 1e-12 { (u_h - u) / denom } else { 0.5 };
                        last_cross = Some(prev_s + (s - prev_s) * frac.clamp(0.0, 1.0));
                    }
                    prev_s = s;
                    prev_u = u;
                    s += 0.25;
                }
                if let Some(rc) = last_cross {
                    crossings.push(rc);
                }
            }
        }

        let closure_frac = crossings.len() as f64 / ISO_DIRECTIONS as f64;
        let (r_h, r_h_std) = if crossings.len() >= (ISO_DIRECTIONS * 3) / 4 {
            let mean = crossings.iter().sum::<f64>() / crossings.len() as f64;
            let var = crossings.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / crossings.len() as f64;
            (mean, var.sqrt())
        } else {
            (0.0, 0.0)
        };

        let mut mass = 0.0;
        let mut core_sum = 0.0;
        let mut core_count = 0.0;
        if r_h > 0.0 {
            let hx = pos[0].round() as isize;
            let hy = pos[1].round() as isize;
            let hz = pos[2].round() as isize;
            let ext = r_h.ceil() as isize;
            let x0 = (hx - ext).max(0) as usize;
            let x1 = (hx + ext).min(n as isize - 1) as usize;
            let y0 = (hy - ext).max(0) as usize;
            let y1 = (hy + ext).min(n as isize - 1) as usize;
            let z0 = (hz - ext).max(0) as usize;
            let z1 = (hz + ext).min(n as isize - 1) as usize;
            for zz in z0..=z1 {
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let dx = xx as f64 - pos[0];
                        let dy = yy as f64 - pos[1];
                        let dz = zz as f64 - pos[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 <= r_h * r_h {
                            mass += self.intelligence[self.idx(xx, yy, zz)];
                            if d2 <= 9.0 {
                                core_sum += self.intelligence[self.idx(xx, yy, zz)];
                                core_count += 1.0;
                            }
                        }
                    }
                }
            }
        }

        let core_i = if core_count > 0.0 { core_sum / core_count } else { 0.0 };
        let vol = 4.0 / 3.0 * std::f64::consts::PI * r_h * r_h * r_h;
        let rho_avg = if vol > 0.0 { mass / vol } else { 0.0 };
        let tau_clock = self.cfg.local_tau(core_i);
        let closure_out = if r_h > 0.0 { closure_frac } else { 0.0 };

        let h = &mut self.hubs[hi];
        h.r_h = r_h;
        h.r_h_std = r_h_std;
        h.closure_frac = closure_out;
        h.mass_enc = mass;
        h.core_i = core_i;
        h.tau_clock = tau_clock;
        h.rho_avg = rho_avg;
        h.active_horizon = r_h > 0.0;
    }

    pub fn max_intelligence_radius(&self) -> f64 {
        let c0 = (self.size / 2) as f64;
        let mut max_r: f64 = 0.0;
        for (i, &iv) in self.intelligence.iter().enumerate() {
            if iv > self.cfg.i_active {
                let (x, y, z) = self.coords(i);
                let r = ((x as f64 - c0).powi(2) + (y as f64 - c0).powi(2) + (z as f64 - c0).powi(2)).sqrt();
                if r > max_r {
                    max_r = r;
                }
            }
        }
        max_r
    }

    pub fn stats(&self) -> Stats {
        let i_active = self.cfg.i_active;
        let u_h_thresh = self.cfg.u_horizon();
        let mut horizon_cells = 0usize;
        let mut surface_cells = 0usize;
        let mut desync_cells = 0usize;
        let mut coherent_cells = 0usize;
        let mut boundary_cells = 0usize;
        let mut active = 0usize;
        let mut sum_r_h = 0.0;
        let mut sum_mass = 0.0;
        let mut active_h = 0usize;
        for i in 0..self.intelligence.len() {
            let iv = self.intelligence[i];
            if iv > i_active {
                active += 1;
                let in_h = self.u_pot[i] >= u_h_thresh;
                let d = !in_h && self.phase_order[i] < self.cfg.coh_threshold;
                if in_h {
                    horizon_cells += 1;
                }
                if d {
                    desync_cells += 1;
                }
                if !in_h && !d {
                    coherent_cells += 1;
                }
            }
            if self.flags[i] & FLAG_SURFACE != 0 {
                surface_cells += 1;
            }
            if self.flags[i] & FLAG_BOUNDARY != 0 {
                boundary_cells += 1;
            }
        }
        for h in &self.hubs {
            if h.active_horizon {
                active_h += 1;
                sum_r_h += h.r_h;
                sum_mass += h.mass_enc;
            }
        }

        let owner_domains = self.count_owner_domains(50);
        Stats {
            owner_domains,
            total_i: self.grid_i_sum(),
            packet_w: self.packet_payload_sum(),
            active,
            n_hubs: self.hubs.len(),
            active_horizons: active_h,
            horizon_cells,
            surface_cells,
            desync_cells,
            coherent_cells,
            boundary_cells,
            boundary_pairs: self.boundary_pairs,
            front_radius: self.max_intelligence_radius(),
            causal_radius: self.cfg.c * self.time,
            mean_r_h: if active_h > 0 { sum_r_h / active_h as f64 } else { 0.0 },
            mean_mass: if active_h > 0 { sum_mass / active_h as f64 } else { 0.0 },
        }
    }

    pub fn count_owner_domains(&self, min_cells: usize) -> usize {
        let n = self.size;
        let total = n * n * n;
        let mut visited = vec![false; total];
        let mut stack = Vec::new();
        let mut domains = 0usize;
        for start in 0..total {
            if visited[start] || self.intelligence[start] <= self.cfg.i_active {
                continue;
            }
            visited[start] = true;
            let owner = self.owner[start];
            stack.clear();
            stack.push(start);
            let mut size = 0usize;
            while let Some(i) = stack.pop() {
                size += 1;
                let (x, y, z) = self.coords(i);
                for (dx, dy, dz) in [(1isize, 0isize, 0isize), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    let nz = z as isize + dz;
                    if nx < 0 || ny < 0 || nz < 0 || (nx as usize) >= n || (ny as usize) >= n || (nz as usize) >= n {
                        continue;
                    }
                    let j = nx as usize + n * (ny as usize + n * nz as usize);
                    if !visited[j] && self.intelligence[j] > self.cfg.i_active && self.owner[j] == owner {
                        visited[j] = true;
                        stack.push(j);
                    }
                }
            }
            if size >= min_cells {
                domains += 1;
            }
        }
        domains
    }

    pub fn escape_fraction(&self, center: [f64; 3], r_start: f64, r_boundary: f64, n_probes: usize, max_steps: u64) -> f64 {
        self.escape_impl(center, r_start, r_boundary, n_probes, max_steps, true)
    }

    pub fn escape_fraction_flat(&self, center: [f64; 3], r_start: f64, r_boundary: f64, n_probes: usize, max_steps: u64) -> f64 {
        self.escape_impl(center, r_start, r_boundary, n_probes, max_steps, false)
    }

    fn escape_impl(&self, center: [f64; 3], r_start: f64, r_boundary: f64, n_probes: usize, max_steps: u64, use_flow: bool) -> f64 {
        if n_probes == 0 {
            return 0.0;
        }
        let c = self.cfg.c;
        let mut escaped = 0usize;
        for k in 0..n_probes {
            let u = 1.0 - 2.0 * (k as f64 + 0.5) / n_probes as f64;
            let rr = (1.0 - u * u).max(0.0).sqrt();
            let theta = k as f64 * 2.399_963_229_728_653;
            let dir = [rr * theta.cos(), u, rr * theta.sin()];
            let mut pos = [
                center[0] + dir[0] * r_start,
                center[1] + dir[1] * r_start,
                center[2] + dir[2] * r_start,
            ];
            for _ in 0..max_steps {
                let gx = pos[0].floor() as isize;
                let gy = pos[1].floor() as isize;
                let gz = pos[2].floor() as isize;
                if gx < 0 || gy < 0 || gz < 0 || (gx as usize) >= self.size || (gy as usize) >= self.size || (gz as usize) >= self.size {
                    break;
                }
                let ci = self.idx(gx as usize, gy as usize, gz as usize);
                let f = if use_flow { self.flow[ci] } else { [0.0; 3] };
                let vx = c * dir[0] + f[0];
                let vy = c * dir[1] + f[1];
                let vz = c * dir[2] + f[2];
                let speed = (vx * vx + vy * vy + vz * vz).sqrt();
                let scale = if speed > c { c / speed } else { 1.0 };
                pos[0] += vx * scale;
                pos[1] += vy * scale;
                pos[2] += vz * scale;
                let dx = pos[0] - center[0];
                let dy = pos[1] - center[1];
                let dz = pos[2] - center[2];
                if (dx * dx + dy * dy + dz * dz).sqrt() >= r_boundary {
                    escaped += 1;
                    break;
                }
            }
        }
        escaped as f64 / n_probes as f64
    }

    pub fn max_packet_step_speed(&self) -> f64 {
        self.max_packet_step
    }
}

fn xm_idx(x: usize) -> usize {
    x.saturating_sub(1)
}
fn xp_idx(x: usize, n: usize) -> usize {
    (x + 1).min(n - 1)
}

fn lattice_hash(ix: i64, iy: i64, iz: i64, salt: u64) -> f64 {
    let mut x = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x = xorshift(x);
    ((x >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
}

fn build_lattice_sites(n: usize, spacing: f64) -> Vec<(usize, [f64; 3])> {
    let span = ((n as f64 * 0.5) / spacing).ceil() as isize + 2;
    let c0 = (n / 2) as f64;
    let mut sites = Vec::new();
    for iz in -span..=span {
        for iy in -span..=span {
            for ix in -span..=span {
                let zero = ix == 0 && iy == 0 && iz == 0;
                let jx = if zero { 0.0 } else { (lattice_hash(ix as i64, iy as i64, iz as i64, 1) - 0.5) * 0.2 * spacing };
                let jy = if zero { 0.0 } else { (lattice_hash(ix as i64, iy as i64, iz as i64, 2) - 0.5) * 0.2 * spacing };
                let jz = if zero { 0.0 } else { (lattice_hash(ix as i64, iy as i64, iz as i64, 3) - 0.5) * 0.2 * spacing };
                let xi = (c0 + ix as f64 * spacing + jx).round() as isize;
                let yi = (c0 + iy as f64 * spacing + jy).round() as isize;
                let zi = (c0 + iz as f64 * spacing + jz).round() as isize;
                if xi < 0 || yi < 0 || zi < 0 || xi >= n as isize || yi >= n as isize || zi >= n as isize {
                    continue;
                }
                let ci = xi as usize + n * (yi as usize + n * zi as usize);
                sites.push((ci, [xi as f64, yi as f64, zi as f64]));
            }
        }
    }
    sites.sort_by(|a, b| a.1[2].total_cmp(&b.1[2]).then(a.1[1].total_cmp(&b.1[1])).then(a.1[0].total_cmp(&b.1[0])));
    sites
}

fn build_source_cells(n: usize, center_idx: usize) -> Vec<usize> {
    let cx = center_idx % n;
    let cy = (center_idx / n) % n;
    let cz = center_idx / (n * n);
    let mut cells = Vec::new();
    for dz in -2isize..=2 {
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                if dx * dx + dy * dy + dz * dz > 9 {
                    continue;
                }
                let x = cx as isize + dx;
                let y = cy as isize + dy;
                let z = cz as isize + dz;
                if x >= 0 && y >= 0 && z >= 0 && (x as usize) < n && (y as usize) < n && (z as usize) < n {
                    cells.push(x as usize + n * (y as usize + n * z as usize));
                }
            }
        }
    }
    cells
}

fn wrap_pi(a: f64) -> f64 {
    let mut x = a;
    if x > PI {
        x -= TWO_PI;
    } else if x < -PI {
        x += TWO_PI;
    }
    x
}

fn wrap_2pi(a: f64) -> f64 {
    let mut x = a;
    if x >= TWO_PI {
        x -= TWO_PI;
    } else if x < 0.0 {
        x += TWO_PI;
    }
    x
}

pub struct Stats {
    pub owner_domains: usize,
    pub total_i: f64,
    pub packet_w: f64,
    pub active: usize,
    pub n_hubs: usize,
    pub active_horizons: usize,
    pub horizon_cells: usize,
    pub surface_cells: usize,
    pub desync_cells: usize,
    pub coherent_cells: usize,
    pub boundary_cells: usize,
    pub boundary_pairs: usize,
    pub front_radius: f64,
    pub causal_radius: f64,
    pub mean_r_h: f64,
    pub mean_mass: f64,
}
