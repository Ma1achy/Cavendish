//! Well-balanced buoyancy and Multigrid-PCG pressure projection on 2:1 balanced octrees (`TASK-S9-02`).
//!
//! Implements the adaptive octree Poisson–Helmholtz projection and hydrostatic-consistent
//! buoyancy solver (`docs/research/fluids.md` §§4.2, 5, 12; `reference/design/voxel.md` §9.2):
//! - Symmetric positive-semidefinite (SPD) flux-conserving octree divergence $D_{\text{vol}}$,
//!   negative-transpose face gradient $G$, and Poisson–Helmholtz operator $L$ with transmissibility
//!   $T_f = a_f A_f / \Delta_f$ across equal-level, 2:1 T-junction, Dirichlet, Neumann, and
//!   solid-obstacle faces.
//! - Well-balanced Boussinesq face buoyancy sharing the exact directional face stencil
//!   $(z_R - z_L) / \Delta_f$ of $(G p)_f$ with optional vertical hydrostatic reference subtraction
//!   $\theta' = \theta - \theta_{\text{ref}}(z)$, holding stratified rest states to machine precision
//!   across graded T-junction interfaces.
//! - Nested minimum-level coarsening octree Multigrid V-cycle preconditioner with exact transpose
//!   prolongation/restriction ($R = P^T$), symmetric forward/backward Gauss–Seidel smoothing, and
//!   connected-component nullspace projection (`MGPCG`).
//! - Exact uniform-octree parity with [`super::MacGrid`] (`pressure.rs`) and conservative graded
//!   plume integration.

use std::collections::VecDeque;

use super::free_surface::{FreeSurfaceControl, FreeSurfaceParams};
use super::octree::{
    BalanceRule, CoarseSide, FaceAxis, FaceKind, OctreeControl, OctreeFace, OctreeFaces, OctreeGrid,
    OctreeLeaf,
};
use super::{
    AdvectionScheme, DomainThermalBoundaries, DomainWallSlip, FluidDims, FluidError, MacGrid, PressureStats,
    SolidMask, ThermalBoundary, TimeIntegrator, WallFace, boundary_thermal_flux, nan_max, tvd_face_value,
};
use crate::Vec3;
use crate::voxel::morton::{block, child};

/// Paired failing control-arm selector for octree buoyancy and projection (`TASK-S9-02`, `TASK-S9-04`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OctreeProjectionControl {
    /// Production well-balanced face-consistent buoyancy and SPD flux-conserving MGPCG projection.
    #[default]
    None,
    /// `OB2`/`OB5`/`PR3` failing control: applies z-face-only buoyancy without `(z_R - z_L)/Delta_f`
    /// on horizontal T-junctions and without hydrostatic subtraction, triggering spurious currents.
    NonWellBalancedBuoyancyControl,
    /// `OB1` failing control: uses unmatched coarse T-junction flux (`F_coarse = F_fine[0]`) and
    /// asymmetric coarse gradient weights, breaking operator symmetry and flux conservation.
    UnbalancedTJunctionFluxControl,
    /// `OB5`/`PR1`/`PR2` failing control: skips pressure projection during dynamic stepping.
    SkipProjectionControl,
    /// `PR1`/`PR4` failing control: omits momentum advection and viscosity (`nu`) during dynamic
    /// stepping, breaking multi-step uniform MAC parity.
    OmitMomentumTermsControl,
}

/// Pressure boundary condition on an outer octree domain wall.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OctreePressureBc {
    /// Closed homogeneous Neumann wall (`a_f = 0`, `dp/dn = 0`, zero normal velocity).
    #[default]
    Neumann,
    /// Open isothermal/outflow Dirichlet pressure boundary (`p = p_wall` at wall plane).
    Dirichlet(f64),
}

impl OctreePressureBc {
    fn validate(self, face_name: &str) -> Result<(), FluidError> {
        if let Self::Dirichlet(p_wall) = self
            && !p_wall.is_finite()
        {
            return Err(FluidError::InvalidParams(format!(
                "Dirichlet pressure on {face_name} must be finite, got {p_wall}"
            )));
        }
        Ok(())
    }
}

/// Pressure boundary conditions on all six outer domain walls (`-x, +x, -y, +y, -z, +z`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DomainPressureBcs {
    /// Pressure condition at `x = origin.x`.
    pub x_min: OctreePressureBc,
    /// Pressure condition at `x = origin.x + domain_size`.
    pub x_max: OctreePressureBc,
    /// Pressure condition at `y = origin.y`.
    pub y_min: OctreePressureBc,
    /// Pressure condition at `y = origin.y + domain_size`.
    pub y_max: OctreePressureBc,
    /// Pressure condition at `z = origin.z`.
    pub z_min: OctreePressureBc,
    /// Pressure condition at `z = origin.z + domain_size`.
    pub z_max: OctreePressureBc,
}

impl DomainPressureBcs {
    /// All six domain walls closed (`Neumann`).
    #[must_use]
    pub const fn sealed_neumann() -> Self {
        Self {
            x_min: OctreePressureBc::Neumann,
            x_max: OctreePressureBc::Neumann,
            y_min: OctreePressureBc::Neumann,
            y_max: OctreePressureBc::Neumann,
            z_min: OctreePressureBc::Neumann,
            z_max: OctreePressureBc::Neumann,
        }
    }

    /// Validates all Dirichlet pressure values for finiteness.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any Dirichlet wall pressure is non-finite.
    pub fn validate(&self) -> Result<(), FluidError> {
        self.x_min.validate("x_min")?;
        self.x_max.validate("x_max")?;
        self.y_min.validate("y_min")?;
        self.y_max.validate("y_max")?;
        self.z_min.validate("z_min")?;
        self.z_max.validate("z_max")?;
        Ok(())
    }

    #[inline]
    const fn wall_bc(&self, axis: FaceAxis, is_max: bool) -> OctreePressureBc {
        match (axis, is_max) {
            (FaceAxis::X, false) => self.x_min,
            (FaceAxis::X, true) => self.x_max,
            (FaceAxis::Y, false) => self.y_min,
            (FaceAxis::Y, true) => self.y_max,
            (FaceAxis::Z, false) => self.z_min,
            (FaceAxis::Z, true) => self.z_max,
        }
    }
}

/// Optional vertical hydrostatic temperature reference $\theta_{\text{ref}}(z)$ subtracted before
/// evaluating face buoyancy (`Popinet 2018` §3).
#[derive(Clone, Copy, Debug, Default)]
pub enum HydrostaticReference {
    /// Zero background profile ($\theta_{\text{ref}}(z) = 0$).
    #[default]
    None,
    /// Uniform constant background $\theta_{\text{ref}}(z) = \theta_0$.
    Constant(f64),
    /// Linear vertical stratification $\theta_{\text{ref}}(z) = \theta_0 + \gamma (z - z_0)$.
    Linear {
        /// Reference temperature perturbation at `z0`, K.
        theta0: f64,
        /// Vertical temperature lapse gradient `d(theta)/dz`, K/m.
        dtheta_dz: f64,
        /// Reference vertical coordinate `z0`, m.
        z0: f64,
    },
    /// Quadratic vertical stratification $\theta_{\text{ref}}(z) = c_0 + c_1 (z - z_0) + c_2 (z - z_0)^2$.
    Quadratic {
        /// Constant coefficient `c0`, K.
        c0: f64,
        /// Linear coefficient `c1`, K/m.
        c1: f64,
        /// Quadratic coefficient `c2`, `K/m^2`.
        c2: f64,
        /// Reference vertical coordinate `z0`, m.
        z0: f64,
    },
    /// Smooth user-supplied vertical profile function $\theta_{\text{ref}}(z)$.
    Profile(fn(f64) -> f64),
}

impl HydrostaticReference {
    /// Validates finite coefficients.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any reference coefficient is non-finite.
    pub fn validate(self) -> Result<(), FluidError> {
        let ok = match self {
            Self::None | Self::Profile(_) => true,
            Self::Constant(t0) => t0.is_finite(),
            Self::Linear { theta0, dtheta_dz, z0 } => {
                theta0.is_finite() && dtheta_dz.is_finite() && z0.is_finite()
            }
            Self::Quadratic { c0, c1, c2, z0 } => {
                c0.is_finite() && c1.is_finite() && c2.is_finite() && z0.is_finite()
            }
        };
        if !ok {
            return Err(FluidError::InvalidParams("HydrostaticReference coefficients must be finite".into()));
        }
        Ok(())
    }

    /// Evaluates $\theta_{\text{ref}}(z)$ at height `z`.
    #[must_use]
    #[inline]
    pub fn eval(self, z: f64) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Constant(t0) => t0,
            Self::Linear { theta0, dtheta_dz, z0 } => theta0 + dtheta_dz * (z - z0),
            Self::Quadratic { c0, c1, c2, z0 } => {
                let dz = z - z0;
                c0 + dz * (c1 + c2 * dz)
            }
            Self::Profile(f) => f(z),
        }
    }
}

/// Linear solver selection for [`OctreePoissonOperator`] and [`OctreeFluidState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OctreeSolverKind {
    /// Nested octree Multigrid V-cycle preconditioned Conjugate Gradient (`MGPCG`).
    Mgpcg {
        /// Maximum PCG iterations.
        max_iters: usize,
        /// L-infinity residual tolerance (applied to both volume residual and scaled `r / h`).
        tol: f64,
        /// Forward Gauss–Seidel pre-smoothing sweeps per level.
        pre_smooth: usize,
        /// Backward Gauss–Seidel post-smoothing sweeps per level.
        post_smooth: usize,
        /// Symmetric forward+backward Gauss–Seidel pairs on the coarsest level.
        coarsest_smooth: usize,
    },
    /// Unpreconditioned Conjugate Gradient (control arm for convergence comparison).
    UnpreconditionedCg {
        /// Maximum CG iterations.
        max_iters: usize,
        /// L-infinity residual tolerance.
        tol: f64,
    },
    /// Diagonal (Jacobi) preconditioned Conjugate Gradient.
    JacobiPcg {
        /// Maximum PCG iterations.
        max_iters: usize,
        /// L-infinity residual tolerance.
        tol: f64,
    },
}

impl OctreeSolverKind {
    /// Validates solver tolerances and symmetric smoother counts.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `tol` is negative or non-finite, or if `Mgpcg` has
    /// `pre_smooth != post_smooth`, `pre_smooth == 0`, or `coarsest_smooth == 0`.
    pub fn validate(self) -> Result<(), FluidError> {
        match self {
            Self::Mgpcg { tol, pre_smooth, post_smooth, coarsest_smooth, .. } => {
                if !tol.is_finite() || tol < 0.0 {
                    return Err(FluidError::InvalidParams(format!("PCG tolerance must be >= 0, got {tol}")));
                }
                if pre_smooth == 0 || pre_smooth != post_smooth {
                    return Err(FluidError::InvalidParams(format!(
                        "MGPCG requires pre_smooth == post_smooth >= 1 for symmetric preconditioning, got ({pre_smooth}, {post_smooth})"
                    )));
                }
                if coarsest_smooth == 0 {
                    return Err(FluidError::InvalidParams("MGPCG requires coarsest_smooth >= 1".into()));
                }
            }
            Self::UnpreconditionedCg { tol, .. } | Self::JacobiPcg { tol, .. } => {
                if !tol.is_finite() || tol < 0.0 {
                    return Err(FluidError::InvalidParams(format!("PCG tolerance must be >= 0, got {tol}")));
                }
            }
        }
        Ok(())
    }
}

impl Default for OctreeSolverKind {
    fn default() -> Self {
        Self::Mgpcg { max_iters: 64, tol: 1e-12, pre_smooth: 2, post_smooth: 2, coarsest_smooth: 24 }
    }
}

/// Solid cell occupancy, open-face fraction masks, and pressure boundary conditions on [`OctreeGrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct OctreeSolidMask {
    /// Per-leaf solid flag (`0` = fluid, `1` = solid), length `leaf_count()`.
    pub solid: Vec<u8>,
    /// Open-face fraction `a_f in [0, 1]` on each active face, length `faces.len()`.
    pub open_frac: Vec<f64>,
    /// Optional Dirichlet pressure value on active boundary faces, length `faces.len()`.
    pub face_dirichlet: Vec<Option<f64>>,
    /// Domain outer wall pressure boundary conditions.
    pub bcs: DomainPressureBcs,
}

impl OctreeSolidMask {
    /// Constructs a sealed domain box with all leaves fluid and all six outer walls closed (`Neumann`).
    #[must_use]
    pub fn sealed_box(grid: &OctreeGrid, faces: &OctreeFaces) -> Self {
        let solid = vec![0u8; grid.leaf_count()];
        Self::from_solid_cells_with_bcs(grid, faces, &solid, DomainPressureBcs::sealed_neumann())
            .expect("sealed_box lengths match")
    }

    /// Builds an [`OctreeSolidMask`] from binary cell solid flags (`0` fluid, non-zero solid) with
    /// sealed Neumann outer walls.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `solid.len() != grid.leaf_count()`.
    pub fn from_solid_cells(
        grid: &OctreeGrid,
        faces: &OctreeFaces,
        solid: &[u8],
    ) -> Result<Self, FluidError> {
        Self::from_solid_cells_with_bcs(grid, faces, solid, DomainPressureBcs::sealed_neumann())
    }

    /// Builds an [`OctreeSolidMask`] from binary cell solid flags and domain pressure boundary conditions.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `solid.len() != grid.leaf_count()`, or
    /// [`FluidError::InvalidParams`] if `bcs` contains non-finite Dirichlet values.
    pub fn from_solid_cells_with_bcs(
        grid: &OctreeGrid,
        faces: &OctreeFaces,
        solid: &[u8],
        bcs: DomainPressureBcs,
    ) -> Result<Self, FluidError> {
        bcs.validate()?;
        if solid.len() != grid.leaf_count() {
            return Err(FluidError::MaskMismatch(format!(
                "solid length {} != octree leaf count {}",
                solid.len(),
                grid.leaf_count()
            )));
        }
        let solid_norm: Vec<u8> = solid.iter().map(|&s| u8::from(s != 0)).collect();
        let mut open_frac = vec![0.0_f64; faces.faces.len()];
        let mut face_dirichlet = vec![None; faces.faces.len()];

        for (f_idx, face) in faces.faces.iter().enumerate() {
            if let Some(l) = face.left_leaf
                && l >= solid_norm.len()
            {
                return Err(FluidError::MaskMismatch(format!(
                    "face {f_idx} left_leaf {l} >= leaf count {}",
                    solid_norm.len()
                )));
            }
            if let Some(r) = face.right_leaf
                && r >= solid_norm.len()
            {
                return Err(FluidError::MaskMismatch(format!(
                    "face {f_idx} right_leaf {r} >= leaf count {}",
                    solid_norm.len()
                )));
            }
            match face.kind {
                FaceKind::BoundaryMin => {
                    let fluid_adj = face.right_leaf.is_some_and(|r| solid_norm[r] == 0);
                    if fluid_adj && let OctreePressureBc::Dirichlet(p_d) = bcs.wall_bc(face.axis, false) {
                        open_frac[f_idx] = 1.0;
                        face_dirichlet[f_idx] = Some(p_d);
                    }
                }
                FaceKind::BoundaryMax => {
                    let fluid_adj = face.left_leaf.is_some_and(|l| solid_norm[l] == 0);
                    if fluid_adj && let OctreePressureBc::Dirichlet(p_d) = bcs.wall_bc(face.axis, true) {
                        open_frac[f_idx] = 1.0;
                        face_dirichlet[f_idx] = Some(p_d);
                    }
                }
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    let open = face.left_leaf.is_some_and(|l| solid_norm[l] == 0)
                        && face.right_leaf.is_some_and(|r| solid_norm[r] == 0);
                    open_frac[f_idx] = if open { 1.0 } else { 0.0 };
                }
            }
        }

        Ok(Self { solid: solid_norm, open_frac, face_dirichlet, bcs })
    }

    /// Maps a uniform [`SolidMask`] onto a fully refined (`level == 0`) octree 1-to-1, preserving
    /// exact open-face fractions `(ax, ay, az)`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if the octree is not fully refined at `level == 0`, or
    /// [`FluidError::MaskMismatch`] if `mask.dims` does not match `grid.dims`.
    pub fn from_uniform_mask(
        grid: &OctreeGrid,
        faces: &OctreeFaces,
        mask: &SolidMask,
    ) -> Result<Self, FluidError> {
        let uniform_dims = grid.dims.to_uniform_fluid_dims()?;
        if mask.dims != uniform_dims {
            return Err(FluidError::MaskMismatch(format!(
                "SolidMask dims ({},{},{}) != octree uniform dims ({},{},{})",
                mask.dims.nx, mask.dims.ny, mask.dims.nz, uniform_dims.nx, uniform_dims.ny, uniform_dims.nz
            )));
        }
        if grid.leaf_count() != uniform_dims.cell_count() || grid.leaves().iter().any(|l| l.level != 0) {
            return Err(FluidError::InvalidDims(
                "octree must be fully refined (all leaves at level 0) for 1-to-1 SolidMask mapping".into(),
            ));
        }

        let mut solid = vec![0u8; grid.leaf_count()];
        for (idx, &leaf) in grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            solid[idx] = mask.solid[uniform_dims.cell_idx(i as usize, j as usize, k as usize)];
        }

        let mut open_frac = vec![0.0_f64; faces.faces.len()];
        let face_dirichlet = vec![None; faces.faces.len()];
        for (f_idx, face) in faces.faces.iter().enumerate() {
            open_frac[f_idx] = uniform_face_lookup(grid, face, &uniform_dims, |ax, i, j, k| match ax {
                FaceAxis::X => mask.ax[uniform_dims.u_idx(i, j, k)],
                FaceAxis::Y => mask.ay[uniform_dims.v_idx(i, j, k)],
                FaceAxis::Z => mask.az[uniform_dims.w_idx(i, j, k)],
            });
        }

        Ok(Self { solid, open_frac, face_dirichlet, bcs: DomainPressureBcs::sealed_neumann() })
    }
}

/// Maps a face of a fully refined (`level == 0`) octree to uniform `(i, j, k)` face coordinates.
fn uniform_face_lookup(
    grid: &OctreeGrid,
    face: &super::octree::OctreeFace,
    dims: &FluidDims,
    read: impl Fn(FaceAxis, usize, usize, usize) -> f64,
) -> f64 {
    match face.kind {
        FaceKind::BoundaryMin => {
            let r = face.right_leaf.expect("BoundaryMin must have right_leaf");
            let [i, j, k] = grid.leaves()[r].coords();
            read(face.axis, i as usize, j as usize, k as usize)
        }
        FaceKind::BoundaryMax => {
            let l = face.left_leaf.expect("BoundaryMax must have left_leaf");
            let [i, j, k] = grid.leaves()[l].coords();
            let (fi, fj, fk) = match face.axis {
                FaceAxis::X => (dims.nx, j as usize, k as usize),
                FaceAxis::Y => (i as usize, dims.ny, k as usize),
                FaceAxis::Z => (i as usize, j as usize, dims.nz),
            };
            read(face.axis, fi, fj, fk)
        }
        FaceKind::Equal => {
            let r = face.right_leaf.expect("Equal face must have right_leaf");
            let [i, j, k] = grid.leaves()[r].coords();
            read(face.axis, i as usize, j as usize, k as usize)
        }
        FaceKind::FineSubFace { .. } => unreachable!("level == 0 uniform octree has no T-junctions"),
    }
}

/// Symmetric positive-semidefinite (SPD) flux-conserving octree Poisson–Helmholtz operator.
#[derive(Clone, Debug)]
pub struct OctreePoissonOperator {
    /// Underlying 2:1 balanced octree grid.
    pub grid: OctreeGrid,
    /// Staggered face & T-junction topology.
    pub faces: OctreeFaces,
    /// Solid and boundary mask.
    pub mask: OctreeSolidMask,
    /// Fluid cell indicator (`1` = fluid, `0` = solid).
    pub fluid: Vec<u8>,
    /// Cell volumes $V_i = h_i^3$, cubic metres.
    pub vol: Vec<f64>,
    /// Normal centre-to-centre (or centre-to-wall) spacing $\Delta_f$ for every face, metres.
    pub face_delta: Vec<f64>,
    /// Face transmissibility $T_f = a_f A_f / \Delta_f$, metres.
    pub face_trans: Vec<f64>,
    /// Accumulated Dirichlet boundary conductance $d_i$ per cell.
    pub dirichlet_diag: Vec<f64>,
    /// Accumulated Dirichlet boundary RHS contribution $\sum T_f p_D$ per cell.
    pub dirichlet_rhs: Vec<f64>,
    /// Helmholtz coefficient $\lambda \le 0$.
    pub helmholtz_lambda: f64,
    /// Active projection control arm.
    pub control: OctreeProjectionControl,
    // CSR sparse matrix representation of `L`.
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    edge_weight: Vec<f64>,
    diag: Vec<f64>,
    // Connected pure-Neumann fluid components for exact nullspace projection.
    pure_neumann_components: Vec<Vec<usize>>,
}

impl OctreePoissonOperator {
    /// Builds the SPD octree Poisson–Helmholtz operator `L = D A D^T - lambda V`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `helmholtz_lambda > 0` or non-finite, or
    /// [`FluidError::MaskMismatch`] if `mask` buffer lengths do not match `grid` / `faces`.
    pub fn build(
        grid: OctreeGrid,
        faces: OctreeFaces,
        mask: OctreeSolidMask,
        helmholtz_lambda: f64,
        control: OctreeProjectionControl,
    ) -> Result<Self, FluidError> {
        if !helmholtz_lambda.is_finite() || helmholtz_lambda > 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "helmholtz_lambda must be finite and <= 0.0, got {helmholtz_lambda}"
            )));
        }
        grid.check_balanced().map_err(|(a, b)| {
            FluidError::InvalidDims(format!("octree is not 2:1 balanced between leaves {a} and {b}"))
        })?;
        let n = grid.leaf_count();
        let f_count = faces.faces.len();
        if mask.solid.len() != n || mask.open_frac.len() != f_count || mask.face_dirichlet.len() != f_count {
            return Err(FluidError::MaskMismatch(
                "OctreeSolidMask buffer lengths do not match grid/faces".into(),
            ));
        }

        let fluid: Vec<u8> = mask.solid.iter().map(|&s| u8::from(s == 0)).collect();
        let vol: Vec<f64> = grid.leaves().iter().map(|l| l.volume(&grid.dims)).collect();

        let mut face_delta = vec![0.0_f64; f_count];
        let mut face_trans = vec![0.0_f64; f_count];
        let mut dirichlet_diag = vec![0.0_f64; n];
        let mut dirichlet_rhs = vec![0.0_f64; n];

        for (f_idx, face) in faces.faces.iter().enumerate() {
            if let Some(l) = face.left_leaf
                && l >= n
            {
                return Err(FluidError::MaskMismatch(format!("face {f_idx} left_leaf {l} >= {n}")));
            }
            if let Some(r) = face.right_leaf
                && r >= n
            {
                return Err(FluidError::MaskMismatch(format!("face {f_idx} right_leaf {r} >= {n}")));
            }
            let a_f = mask.open_frac[f_idx];
            if !a_f.is_finite() || !(0.0..=1.0).contains(&a_f) {
                return Err(FluidError::InvalidParams(format!(
                    "open_frac[{f_idx}] must be finite and in [0, 1], got {a_f}"
                )));
            }
            if let Some(p_d) = mask.face_dirichlet[f_idx]
                && !p_d.is_finite()
            {
                return Err(FluidError::InvalidParams(format!(
                    "face_dirichlet[{f_idx}] must be finite, got {p_d}"
                )));
            }
            match face.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => {
                    let adj = face.left_leaf.or(face.right_leaf).expect("boundary face has adjacent leaf");
                    if mask.face_dirichlet[f_idx].is_none() && a_f > 0.0 {
                        return Err(FluidError::InvalidParams(format!(
                            "Neumann boundary face {f_idx} must have open_frac == 0.0, got {a_f}"
                        )));
                    }
                    if fluid[adj] == 0 && a_f > 0.0 {
                        return Err(FluidError::InvalidParams(format!(
                            "solid-adjacent boundary face {f_idx} must have open_frac == 0.0, got {a_f}"
                        )));
                    }
                }
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    if mask.face_dirichlet[f_idx].is_some() {
                        return Err(FluidError::InvalidParams(format!(
                            "interior face {f_idx} cannot carry Dirichlet boundary condition"
                        )));
                    }
                    let l = face.left_leaf.expect("interior face has left_leaf");
                    let r = face.right_leaf.expect("interior face has right_leaf");
                    if (fluid[l] == 0 || fluid[r] == 0) && a_f > 0.0 {
                        return Err(FluidError::InvalidParams(format!(
                            "solid-adjacent interior face {f_idx} must have open_frac == 0.0, got {a_f}"
                        )));
                    }
                }
            }

            let delta = match (face.left_leaf, face.right_leaf) {
                (Some(l), Some(r)) => {
                    0.5 * (grid.leaves()[l].pitch(&grid.dims) + grid.leaves()[r].pitch(&grid.dims))
                }
                (Some(l), None) => 0.5 * grid.leaves()[l].pitch(&grid.dims),
                (None, Some(r)) => 0.5 * grid.leaves()[r].pitch(&grid.dims),
                (None, None) => unreachable!("face must have at least one adjacent leaf"),
            };
            face_delta[f_idx] = delta;
            let t_f = a_f * face.area / delta;
            face_trans[f_idx] = t_f;

            if let Some(p_d) = mask.face_dirichlet[f_idx]
                && t_f > 0.0
            {
                let adj = face.left_leaf.or(face.right_leaf).expect("boundary face has adjacent leaf");
                dirichlet_diag[adj] += t_f;
                dirichlet_rhs[adj] += t_f * p_d;
            }
        }

        let (row_ptr, col_idx, edge_weight, diag) = build_csr_from_faces(
            n,
            &fluid,
            &vol,
            &faces,
            &mask.open_frac,
            &face_delta,
            &face_trans,
            &dirichlet_diag,
            helmholtz_lambda,
            control,
        );

        let pure_neumann_components = find_pure_neumann_components(
            n,
            &fluid,
            &row_ptr,
            &col_idx,
            &edge_weight,
            &dirichlet_diag,
            helmholtz_lambda,
        );

        Ok(Self {
            grid,
            faces,
            mask,
            fluid,
            vol,
            face_delta,
            face_trans,
            dirichlet_diag,
            dirichlet_rhs,
            helmholtz_lambda,
            control,
            row_ptr,
            col_idx,
            edge_weight,
            diag,
            pure_neumann_components,
        })
    }

    /// Builds the SPD ghost-fluid Poisson operator for free-surface liquid cells
    /// (`mask.solid[i] == 0 && phi_ls[i] < 0.0`), enforcing sub-cell Dirichlet pressure
    /// `p'_kin = -g_vec · (x_Gamma - x_ref)` on open liquid–air faces (`Gibou et al. 2002`).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `grid` is not 2:1 balanced,
    /// [`FluidError::InvalidParams`] if `params`, `phi_ls`, or `mask` contain non-finite or
    /// out-of-range values, or [`FluidError::MaskMismatch`] if buffer lengths mismatch `grid`/`faces`.
    pub fn build_free_surface(
        grid: OctreeGrid,
        faces: OctreeFaces,
        mut mask: OctreeSolidMask,
        phi_ls: &[f64],
        params: &FreeSurfaceParams,
        control: OctreeProjectionControl,
    ) -> Result<Self, FluidError> {
        params.validate()?;
        grid.check_balanced().map_err(|(a, b)| {
            FluidError::InvalidDims(format!("octree is not 2:1 balanced between leaves {a} and {b}"))
        })?;
        let n = grid.leaf_count();
        let f_count = faces.faces.len();
        if mask.solid.len() != n
            || mask.open_frac.len() != f_count
            || mask.face_dirichlet.len() != f_count
            || phi_ls.len() != n
        {
            return Err(FluidError::MaskMismatch(
                "OctreeSolidMask or phi_ls buffer lengths do not match grid/faces".into(),
            ));
        }
        for (i, &phi) in phi_ls.iter().enumerate() {
            if !phi.is_finite() {
                return Err(FluidError::InvalidParams(format!("phi_ls[{i}] must be finite, got {phi}")));
            }
        }

        let fluid: Vec<u8> = (0..n).map(|i| u8::from(mask.solid[i] == 0 && phi_ls[i] < 0.0)).collect();
        let vol: Vec<f64> = grid.leaves().iter().map(|l| l.volume(&grid.dims)).collect();
        let full_pressure_ctrl = params.control == FreeSurfaceControl::FullPressureControl;
        let g_vec = params.effective_gravity_vec();
        let ref_point = params.effective_ref_point();

        let mut face_delta = vec![0.0_f64; f_count];
        let mut face_trans = vec![0.0_f64; f_count];
        let mut dirichlet_diag = vec![0.0_f64; n];
        let mut dirichlet_rhs = vec![0.0_f64; n];

        for (f_idx, face) in faces.faces.iter().enumerate() {
            if let Some(l) = face.left_leaf
                && l >= n
            {
                return Err(FluidError::MaskMismatch(format!("face {f_idx} left_leaf {l} >= {n}")));
            }
            if let Some(r) = face.right_leaf
                && r >= n
            {
                return Err(FluidError::MaskMismatch(format!("face {f_idx} right_leaf {r} >= {n}")));
            }
            let a_f = mask.open_frac[f_idx];
            if !a_f.is_finite() || !(0.0..=1.0).contains(&a_f) {
                return Err(FluidError::InvalidParams(format!(
                    "open_frac[{f_idx}] must be finite and in [0, 1], got {a_f}"
                )));
            }
            let raw_delta = match (face.left_leaf, face.right_leaf) {
                (Some(l), Some(r)) => {
                    0.5 * (grid.leaves()[l].pitch(&grid.dims) + grid.leaves()[r].pitch(&grid.dims))
                }
                (Some(l), None) => 0.5 * grid.leaves()[l].pitch(&grid.dims),
                (None, Some(r)) => 0.5 * grid.leaves()[r].pitch(&grid.dims),
                (None, None) => unreachable!("face must have at least one adjacent leaf"),
            };

            match face.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => {
                    let adj = face.left_leaf.or(face.right_leaf).expect("boundary face has adjacent leaf");
                    if let Some(p_d) = mask.face_dirichlet[f_idx] {
                        if !p_d.is_finite() {
                            return Err(FluidError::InvalidParams(format!(
                                "face_dirichlet[{f_idx}] must be finite, got {p_d}"
                            )));
                        }
                        if mask.solid[adj] != 0 && a_f > 0.0 {
                            return Err(FluidError::InvalidParams(format!(
                                "solid-adjacent boundary face {f_idx} must have open_frac == 0.0, got {a_f}"
                            )));
                        }
                        face_delta[f_idx] = raw_delta;
                        if fluid[adj] != 0 && a_f > 0.0 {
                            let t_f = a_f * face.area / raw_delta;
                            face_trans[f_idx] = t_f;
                            dirichlet_diag[adj] += t_f;
                            dirichlet_rhs[adj] += t_f * p_d;
                        }
                    } else if a_f > 0.0 {
                        return Err(FluidError::InvalidParams(format!(
                            "Neumann boundary face {f_idx} must have open_frac == 0.0, got {a_f}"
                        )));
                    } else {
                        face_delta[f_idx] = raw_delta;
                    }
                }
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    let l = face.left_leaf.expect("interior face has left_leaf");
                    let r = face.right_leaf.expect("interior face has right_leaf");
                    mask.face_dirichlet[f_idx] = None;
                    if (mask.solid[l] != 0 || mask.solid[r] != 0) && a_f > 0.0 {
                        return Err(FluidError::InvalidParams(format!(
                            "solid-adjacent interior face {f_idx} must have open_frac == 0.0, got {a_f}"
                        )));
                    }
                    if a_f > 0.0 && mask.solid[l] == 0 && mask.solid[r] == 0 {
                        if fluid[l] != 0 && fluid[r] != 0 {
                            face_delta[f_idx] = raw_delta;
                            face_trans[f_idx] = a_f * face.area / raw_delta;
                        } else if (fluid[l] != 0) != (fluid[r] != 0) {
                            let (liq, air) = if fluid[l] != 0 { (l, r) } else { (r, l) };
                            let abs_l = phi_ls[liq].abs();
                            let abs_a = phi_ls[air].abs();
                            let theta = if full_pressure_ctrl {
                                1.0
                            } else {
                                (abs_l / (abs_l + abs_a).max(1e-30)).clamp(params.theta_min, 1.0)
                            };
                            let x_l = grid.leaves()[liq].centre(&grid.dims);
                            let x_a = grid.leaves()[air].centre(&grid.dims);
                            let x_gamma = x_l + (x_a - x_l) * theta;
                            let p_kin_gamma =
                                if full_pressure_ctrl { 0.0 } else { -g_vec.dot(x_gamma - ref_point) };
                            let delta = theta * raw_delta;
                            let t_f = a_f * face.area / delta;
                            face_delta[f_idx] = delta;
                            face_trans[f_idx] = t_f;
                            mask.face_dirichlet[f_idx] = Some(p_kin_gamma);
                            dirichlet_diag[liq] += t_f;
                            dirichlet_rhs[liq] += t_f * p_kin_gamma;
                        } else {
                            face_delta[f_idx] = raw_delta;
                        }
                    } else {
                        face_delta[f_idx] = raw_delta;
                    }
                }
            }
        }

        let (row_ptr, col_idx, edge_weight, diag) = build_csr_from_faces(
            n,
            &fluid,
            &vol,
            &faces,
            &mask.open_frac,
            &face_delta,
            &face_trans,
            &dirichlet_diag,
            0.0,
            control,
        );

        let pure_neumann_components =
            find_pure_neumann_components(n, &fluid, &row_ptr, &col_idx, &edge_weight, &dirichlet_diag, 0.0);

        Ok(Self {
            grid,
            faces,
            mask,
            fluid,
            vol,
            face_delta,
            face_trans,
            dirichlet_diag,
            dirichlet_rhs,
            helmholtz_lambda: 0.0,
            control,
            row_ptr,
            col_idx,
            edge_weight,
            diag,
            pure_neumann_components,
        })
    }

    /// Number of octree leaves (rows of `L`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.fluid.len()
    }

    /// Returns `true` when the operator has zero leaves.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fluid.is_empty()
    }

    /// Connected pure-Neumann fluid components whose constant nullspace mode is projected out.
    #[must_use]
    pub fn pure_neumann_components(&self) -> &[Vec<usize>] {
        &self.pure_neumann_components
    }

    /// Applies the discrete operator `out = L x` across all fluid cells (`0.0` on solid cells).
    ///
    /// # Panics
    /// Panics if `x.len() != self.len()` or `out.len() != self.len()`.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        assert_eq!(x.len(), self.fluid.len(), "input vector length mismatch");
        assert_eq!(out.len(), self.fluid.len(), "output vector length mismatch");
        csr_apply(&self.fluid, &self.row_ptr, &self.col_idx, &self.edge_weight, &self.diag, x, out);
    }

    /// Evaluates volume-integrated discrete divergence `(D_vol u)_i = sum_{f in d i} s_{i,f} a_f A_f u_f`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `face_velocities.len() != self.faces.faces.len()`.
    pub fn compute_volume_divergence(&self, face_velocities: &[f64]) -> Result<Vec<f64>, FluidError> {
        if face_velocities.len() != self.faces.faces.len() {
            return Err(FluidError::MaskMismatch(format!(
                "face_velocities length {} != face count {}",
                face_velocities.len(),
                self.faces.faces.len()
            )));
        }
        let mut net_flux = vec![0.0_f64; self.fluid.len()];
        for (f_idx, face) in self.faces.faces.iter().enumerate() {
            let a_f = self.mask.open_frac[f_idx];
            if a_f <= 0.0 {
                continue;
            }
            let flux = a_f * face.area * face_velocities[f_idx];
            match face.kind {
                FaceKind::BoundaryMin => {
                    if let Some(r) = face.right_leaf
                        && self.fluid[r] != 0
                    {
                        net_flux[r] -= flux;
                    }
                }
                FaceKind::BoundaryMax => {
                    if let Some(l) = face.left_leaf
                        && self.fluid[l] != 0
                    {
                        net_flux[l] += flux;
                    }
                }
                FaceKind::Equal => {
                    if let Some(l) = face.left_leaf
                        && self.fluid[l] != 0
                    {
                        net_flux[l] += flux;
                    }
                    if let Some(r) = face.right_leaf
                        && self.fluid[r] != 0
                    {
                        net_flux[r] -= flux;
                    }
                }
                FaceKind::FineSubFace { coarse_side, .. } => match coarse_side {
                    CoarseSide::Left => {
                        if let Some(r) = face.right_leaf
                            && self.fluid[r] != 0
                        {
                            net_flux[r] -= flux;
                        }
                    }
                    CoarseSide::Right => {
                        if let Some(l) = face.left_leaf
                            && self.fluid[l] != 0
                        {
                            net_flux[l] += flux;
                        }
                    }
                },
            }
        }

        let unbalanced = self.control == OctreeProjectionControl::UnbalancedTJunctionFluxControl;
        for tj in &self.faces.t_junctions {
            if self.fluid[tj.coarse_leaf] == 0 {
                continue;
            }
            let c_flux = if unbalanced {
                let f0 = tj.fine_faces[0];
                self.mask.open_frac[f0] * tj.coarse_area * face_velocities[f0]
            } else {
                tj.fine_faces
                    .iter()
                    .map(|&fi| self.mask.open_frac[fi] * self.faces.faces[fi].area * face_velocities[fi])
                    .sum()
            };
            match tj.coarse_side {
                CoarseSide::Left => net_flux[tj.coarse_leaf] += c_flux,
                CoarseSide::Right => net_flux[tj.coarse_leaf] -= c_flux,
            }
        }

        Ok(net_flux)
    }

    /// Evaluates cell-averaged discrete divergence `(D u)_i = (1 / V_i) (D_vol u)_i`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `face_velocities.len() != self.faces.faces.len()`.
    pub fn compute_divergence(&self, face_velocities: &[f64]) -> Result<Vec<f64>, FluidError> {
        let mut div = self.compute_volume_divergence(face_velocities)?;
        for (d, &v) in div.iter_mut().zip(self.vol.iter()) {
            *d /= v;
        }
        Ok(div)
    }

    /// Builds the Poisson RHS `rhs = -(1 / dt) D_vol u* + dirichlet_rhs` from unprojected face
    /// velocities `face_velocities`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `dt <= 0` or non-finite, or
    /// [`FluidError::MaskMismatch`] if `face_velocities.len() != self.faces.faces.len()`.
    pub fn build_projection_rhs(&self, face_velocities: &[f64], dt: f64) -> Result<Vec<f64>, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        let mut rhs = self.compute_volume_divergence(face_velocities)?;
        let inv_dt = -1.0 / dt;
        for (i, r) in rhs.iter_mut().enumerate() {
            if self.fluid[i] != 0 {
                *r = *r * inv_dt + self.dirichlet_rhs[i];
            } else {
                *r = 0.0;
            }
        }
        Ok(rhs)
    }

    /// Projects `face_velocities` using solved pressure `p`: `u^{n+1} = u* - dt * G p`, zeroing all
    /// closed faces (`a_f == 0`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if slice lengths mismatch `leaves` or `faces`.
    pub fn apply_pressure_gradient(
        &self,
        p: &[f64],
        dt: f64,
        face_velocities: &mut [f64],
    ) -> Result<(), FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        if p.len() != self.fluid.len() || face_velocities.len() != self.faces.faces.len() {
            return Err(FluidError::MaskMismatch(
                "pressure or face_velocities length mismatch in apply_pressure_gradient".into(),
            ));
        }
        for (f_idx, face) in self.faces.faces.iter().enumerate() {
            if self.mask.open_frac[f_idx] <= 0.0 {
                face_velocities[f_idx] = 0.0;
                continue;
            }
            let delta = self.face_delta[f_idx];
            match face.kind {
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    let l = face.left_leaf.expect("interior face has left_leaf");
                    let r = face.right_leaf.expect("interior face has right_leaf");
                    if let Some(p_d) = self.mask.face_dirichlet[f_idx] {
                        if self.fluid[l] != 0 && self.fluid[r] == 0 {
                            face_velocities[f_idx] -= dt * (p_d - p[l]) / delta;
                        } else if self.fluid[r] != 0 && self.fluid[l] == 0 {
                            face_velocities[f_idx] -= dt * (p[r] - p_d) / delta;
                        }
                    } else if self.fluid[l] != 0 && self.fluid[r] != 0 {
                        face_velocities[f_idx] -= dt * (p[r] - p[l]) / delta;
                    }
                }
                FaceKind::BoundaryMin => {
                    if let (Some(p_d), Some(r)) = (self.mask.face_dirichlet[f_idx], face.right_leaf) {
                        if self.fluid[r] != 0 {
                            face_velocities[f_idx] -= dt * (p[r] - p_d) / delta;
                        }
                    } else {
                        face_velocities[f_idx] = 0.0;
                    }
                }
                FaceKind::BoundaryMax => {
                    if let (Some(p_d), Some(l)) = (self.mask.face_dirichlet[f_idx], face.left_leaf) {
                        if self.fluid[l] != 0 {
                            face_velocities[f_idx] -= dt * (p_d - p[l]) / delta;
                        }
                    } else {
                        face_velocities[f_idx] = 0.0;
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates L-infinity residual `max_fluid |rhs - L p|` and scaled `max_fluid |rhs - L p| / h_i`.
    #[must_use]
    pub fn residual_inf(&self, p: &[f64], rhs: &[f64]) -> (f64, f64) {
        let mut max_raw = 0.0_f64;
        let mut max_scaled = 0.0_f64;
        for i in 0..self.fluid.len() {
            if self.fluid[i] == 0 {
                continue;
            }
            let mut sum_nb = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum_nb += self.edge_weight[k] * p[self.col_idx[k]];
            }
            let lp = self.diag[i] * p[i] - sum_nb;
            let res = (rhs[i] - lp).abs();
            let h_i = self.grid.leaves()[i].pitch(&self.grid.dims);
            max_raw = nan_max(max_raw, res);
            max_scaled = nan_max(max_scaled, res / h_i);
        }
        (max_raw, max_scaled)
    }
}

/// One level in the nested octree multigrid hierarchy.
#[derive(Clone, Debug)]
struct OctreeMgLevel {
    fluid: Vec<u8>,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    edge_weight: Vec<f64>,
    diag: Vec<f64>,
    /// Mapping `fine_cell_idx -> coarse_cell_idx` into `level + 1` (present for all non-coarsest levels).
    fine_to_coarse: Option<Vec<usize>>,
    x: Vec<f64>,
    b: Vec<f64>,
}

impl OctreeMgLevel {
    fn sgs_forward(&mut self) {
        for i in 0..self.fluid.len() {
            if self.fluid[i] == 0 || self.diag[i] <= 1e-30 {
                self.x[i] = 0.0;
                continue;
            }
            let mut sum_nb = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum_nb += self.edge_weight[k] * self.x[self.col_idx[k]];
            }
            self.x[i] = (self.b[i] + sum_nb) / self.diag[i];
        }
    }

    fn sgs_backward(&mut self) {
        for i in (0..self.fluid.len()).rev() {
            if self.fluid[i] == 0 || self.diag[i] <= 1e-30 {
                self.x[i] = 0.0;
                continue;
            }
            let mut sum_nb = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum_nb += self.edge_weight[k] * self.x[self.col_idx[k]];
            }
            self.x[i] = (self.b[i] + sum_nb) / self.diag[i];
        }
    }
}

/// Nested octree Multigrid V-cycle hierarchy + PCG solver scratch buffers (`TASK-S9-02`).
#[derive(Clone, Debug)]
pub struct OctreeMgHierarchy {
    levels: Vec<OctreeMgLevel>,
    pitch_finest: Vec<f64>,
    pure_neumann_components: Vec<Vec<usize>>,
    // Reusable Krylov scratch vectors at level 0.
    r: Vec<f64>,
    z: Vec<f64>,
    d: Vec<f64>,
    q: Vec<f64>,
}

impl OctreeMgHierarchy {
    /// Builds the nested minimum-level coarsening octree hierarchy from `op` using exact Galerkin
    /// coarse operators $L_c = P^T L_f P$.
    #[must_use]
    pub fn build(op: &OctreePoissonOperator) -> Self {
        let n0 = op.len();
        let pitch_finest: Vec<f64> = op.grid.leaves().iter().map(|l| l.pitch(&op.grid.dims)).collect();

        let mut levels = Vec::new();
        let mut cur_grid = op.grid.clone();
        let mut cur_fluid = op.fluid.clone();
        let mut cur_mass: Vec<f64> =
            (0..n0)
                .map(|i| {
                    if op.fluid[i] != 0 {
                        op.dirichlet_diag[i] - op.helmholtz_lambda * op.vol[i]
                    } else {
                        0.0
                    }
                })
                .collect();
        let mut cur_row_ptr = op.row_ptr.clone();
        let mut cur_col_idx = op.col_idx.clone();
        let mut cur_edge_weight = op.edge_weight.clone();
        let mut cur_diag = op.diag.clone();

        loop {
            let n_cur = cur_grid.leaf_count();
            let min_level =
                cur_grid.leaves().iter().map(|l| l.level).min().unwrap_or(cur_grid.dims.max_level);
            if n_cur <= 8 || min_level >= cur_grid.dims.max_level {
                levels.push(OctreeMgLevel {
                    fluid: cur_fluid,
                    row_ptr: cur_row_ptr,
                    col_idx: cur_col_idx,
                    edge_weight: cur_edge_weight,
                    diag: cur_diag,
                    fine_to_coarse: None,
                    x: vec![0.0; n_cur],
                    b: vec![0.0; n_cur],
                });
                break;
            }

            // Merge every 8-sibling group at `min_level` into its `min_level + 1` parent.
            let leaves = cur_grid.leaves();
            let mut next_leaves = Vec::with_capacity(n_cur);
            let mut fine_to_coarse = vec![0usize; n_cur];
            let mut next_fluid = Vec::with_capacity(n_cur);
            let mut next_mass = Vec::with_capacity(n_cur);
            let mut i = 0usize;
            while i < n_cur {
                let leaf = leaves[i];
                let c_idx = next_leaves.len();
                if leaf.level == min_level
                    && i + 7 < n_cur
                    && block(leaf.key, min_level + 1) == leaf.key
                    && (0..8).all(|o| {
                        let s = leaves[i + o];
                        s.level == min_level && s.key == child(leaf.key, min_level + 1, o as u32)
                    })
                {
                    next_leaves.push(OctreeLeaf { key: leaf.key, level: min_level + 1 });
                    let mut any_fluid = 0u8;
                    let mut mass_sum = 0.0_f64;
                    for o in 0..8 {
                        fine_to_coarse[i + o] = c_idx;
                        any_fluid |= cur_fluid[i + o];
                        mass_sum += cur_mass[i + o];
                    }
                    next_fluid.push(any_fluid);
                    next_mass.push(mass_sum);
                    i += 8;
                } else {
                    next_leaves.push(leaf);
                    fine_to_coarse[i] = c_idx;
                    next_fluid.push(cur_fluid[i]);
                    next_mass.push(cur_mass[i]);
                    i += 1;
                }
            }

            // Assemble exact Galerkin coarse operator L_c = P^T L_f P before moving `cur_*`.
            let n_next = next_leaves.len();
            let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_next];
            for fi in 0..n_cur {
                if cur_fluid[fi] == 0 {
                    continue;
                }
                let pi = fine_to_coarse[fi];
                for k in cur_row_ptr[fi]..cur_row_ptr[fi + 1] {
                    let fj = cur_col_idx[k];
                    if cur_fluid[fj] == 0 {
                        continue;
                    }
                    let pj = fine_to_coarse[fj];
                    if pi != pj {
                        adj[pi].push((pj, cur_edge_weight[k]));
                    }
                }
            }

            let mut next_row_ptr = Vec::with_capacity(n_next + 1);
            let mut next_col_idx = Vec::with_capacity(n_next * 6);
            let mut next_edge_weight = Vec::with_capacity(n_next * 6);
            let mut next_diag = vec![0.0_f64; n_next];
            next_row_ptr.push(0);
            for (pi, row) in adj.iter_mut().enumerate() {
                if next_fluid[pi] == 0 {
                    next_row_ptr.push(next_col_idx.len());
                    continue;
                }
                row.sort_unstable_by_key(|e| e.0);
                let mut merged_end = 0usize;
                for k in 0..row.len() {
                    if merged_end > 0 && row[merged_end - 1].0 == row[k].0 {
                        row[merged_end - 1].1 += row[k].1;
                    } else {
                        row[merged_end] = row[k];
                        merged_end += 1;
                    }
                }
                row.truncate(merged_end);
                let mut edge_sum = 0.0_f64;
                for &(pj, w) in row.iter() {
                    next_col_idx.push(pj);
                    next_edge_weight.push(w);
                    edge_sum += w;
                }
                next_diag[pi] = edge_sum + next_mass[pi];
                next_row_ptr.push(next_col_idx.len());
            }

            levels.push(OctreeMgLevel {
                fluid: cur_fluid,
                row_ptr: cur_row_ptr,
                col_idx: cur_col_idx,
                edge_weight: cur_edge_weight,
                diag: cur_diag,
                fine_to_coarse: Some(fine_to_coarse),
                x: vec![0.0; n_cur],
                b: vec![0.0; n_cur],
            });

            cur_grid =
                OctreeGrid::from_balanced_leaves(cur_grid.dims, cur_grid.rule, cur_grid.control, next_leaves);
            cur_fluid = next_fluid;
            cur_mass = next_mass;
            cur_row_ptr = next_row_ptr;
            cur_col_idx = next_col_idx;
            cur_edge_weight = next_edge_weight;
            cur_diag = next_diag;
        }

        Self {
            levels,
            pitch_finest,
            pure_neumann_components: op.pure_neumann_components.clone(),
            r: vec![0.0; n0],
            z: vec![0.0; n0],
            d: vec![0.0; n0],
            q: vec![0.0; n0],
        }
    }

    /// Number of nested octree levels in this multigrid hierarchy.
    #[must_use]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Solves `L p = rhs` using the specified [`OctreeSolverKind`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if `tol < 0` or non-finite, or
    /// [`FluidError::MaskMismatch`] if `p` or `rhs` length differs from level 0.
    pub fn solve(
        &mut self,
        op: &OctreePoissonOperator,
        p: &mut [f64],
        rhs: &[f64],
        solver: OctreeSolverKind,
    ) -> Result<PressureStats, FluidError> {
        let n = self.levels[0].fluid.len();
        if p.len() != n || rhs.len() != n {
            return Err(FluidError::MaskMismatch(format!(
                "p/rhs lengths ({}, {}) != operator size {n}",
                p.len(),
                rhs.len()
            )));
        }
        if n == 0 || self.levels[0].fluid.iter().all(|&f| f == 0) {
            return Ok(PressureStats::default());
        }

        solver.validate()?;
        let (max_iters, tol, precond) = match solver {
            OctreeSolverKind::Mgpcg { max_iters, tol, pre_smooth, post_smooth, coarsest_smooth } => {
                (max_iters, tol, PrecondMode::Multigrid { pre_smooth, post_smooth, coarsest_smooth })
            }
            OctreeSolverKind::UnpreconditionedCg { max_iters, tol } => {
                (max_iters, tol, PrecondMode::Identity)
            }
            OctreeSolverKind::JacobiPcg { max_iters, tol } => (max_iters, tol, PrecondMode::Jacobi),
        };

        // r = rhs - L p (with pure-Neumann component compatibility mean removed).
        self.r.copy_from_slice(rhs);
        project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, &mut self.r);
        op.apply(p, &mut self.q);
        for i in 0..n {
            self.r[i] -= self.q[i];
        }
        project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, &mut self.r);

        let mut res_inf = self.max_scaled_residual(&self.r);
        if res_inf <= tol {
            project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, p);
            let (raw_r, scaled_r) = op.residual_inf(p, rhs);
            return Ok(PressureStats { iterations: 0, residual_inf: raw_r.max(scaled_r) });
        }

        self.apply_preconditioner(precond);
        self.d.copy_from_slice(&self.z);

        let mut rz = dot_fluid(&self.r, &self.z, &self.levels[0].fluid);
        let rz0 = rz.abs().max(1e-300);
        let op_diag_max = self.levels[0].diag.iter().copied().fold(0.0_f64, nan_max).max(1e-300);
        let mut iters = 0usize;

        for iter in 1..=max_iters {
            if rz.abs() <= 1e-30 * rz0 {
                break;
            }
            op.apply(&self.d, &mut self.q);
            let dq = dot_fluid(&self.d, &self.q, &self.levels[0].fluid);
            let dd = dot_fluid(&self.d, &self.d, &self.levels[0].fluid);
            if dq <= 1e-30 * dd * op_diag_max {
                break;
            }
            let alpha = rz / dq;
            let fluid0 = &self.levels[0].fluid;
            for i in 0..n {
                if fluid0[i] != 0 {
                    p[i] += alpha * self.d[i];
                    self.r[i] -= alpha * self.q[i];
                }
            }
            project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, &mut self.r);
            iters = iter;
            res_inf = self.max_scaled_residual(&self.r);
            if res_inf <= tol {
                break;
            }
            self.apply_preconditioner(precond);
            let rz_next = dot_fluid(&self.r, &self.z, &self.levels[0].fluid);
            if rz_next.abs() <= 1e-30 * rz0 {
                break;
            }
            let beta = rz_next / rz;
            let fluid0 = &self.levels[0].fluid;
            for i in 0..n {
                if fluid0[i] != 0 {
                    self.d[i] = self.z[i] + beta * self.d[i];
                }
            }
            rz = rz_next;
        }

        project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, p);
        let (raw_r, scaled_r) = op.residual_inf(p, rhs);
        Ok(PressureStats { iterations: iters, residual_inf: raw_r.max(scaled_r) })
    }

    /// Executes one standalone symmetric Multigrid V-cycle (`x` initial guess -> updated `x`).
    fn v_cycle_level(
        &mut self,
        level_idx: usize,
        pre_smooth: usize,
        post_smooth: usize,
        coarsest_smooth: usize,
    ) {
        let last_idx = self.levels.len() - 1;
        if level_idx == last_idx {
            let lvl = &mut self.levels[level_idx];
            for _ in 0..coarsest_smooth {
                lvl.sgs_forward();
                lvl.sgs_backward();
            }
            return;
        }

        // Pre-smooth (Forward Gauss-Seidel).
        {
            let lvl = &mut self.levels[level_idx];
            for _ in 0..pre_smooth {
                lvl.sgs_forward();
            }
        }

        // Compute fine residual r = b - L x and restrict via exact transpose R = P^T (direct sum).
        {
            let (left, right) = self.levels.split_at_mut(level_idx + 1);
            let fine = &left[level_idx];
            let coarse = &mut right[0];
            coarse.x.fill(0.0);
            coarse.b.fill(0.0);
            let map = fine.fine_to_coarse.as_ref().expect("non-coarsest level must have fine_to_coarse");
            for i in 0..fine.fluid.len() {
                if fine.fluid[i] == 0 {
                    continue;
                }
                let mut sum_nb = 0.0_f64;
                for k in fine.row_ptr[i]..fine.row_ptr[i + 1] {
                    sum_nb += fine.edge_weight[k] * fine.x[fine.col_idx[k]];
                }
                let res = fine.b[i] - (fine.diag[i] * fine.x[i] - sum_nb);
                let c_idx = map[i];
                if coarse.fluid[c_idx] != 0 {
                    coarse.b[c_idx] += res;
                }
            }
        }

        // Recurse.
        self.v_cycle_level(level_idx + 1, pre_smooth, post_smooth, coarsest_smooth);

        // Prolongate piecewise-constant coarse correction P onto fluid cells.
        {
            let (left, right) = self.levels.split_at_mut(level_idx + 1);
            let fine = &mut left[level_idx];
            let coarse = &right[0];
            let map = fine.fine_to_coarse.as_ref().expect("non-coarsest level must have fine_to_coarse");
            for i in 0..fine.fluid.len() {
                if fine.fluid[i] != 0 {
                    fine.x[i] += coarse.x[map[i]];
                }
            }
        }

        // Post-smooth (Backward Gauss-Seidel, exact transpose of forward pre-smooth).
        {
            let lvl = &mut self.levels[level_idx];
            for _ in 0..post_smooth {
                lvl.sgs_backward();
            }
        }
    }

    fn apply_preconditioner(&mut self, mode: PrecondMode) {
        let n = self.levels[0].fluid.len();
        match mode {
            PrecondMode::Multigrid { pre_smooth, post_smooth, coarsest_smooth } => {
                self.levels[0].x.fill(0.0);
                self.levels[0].b.copy_from_slice(&self.r);
                self.v_cycle_level(0, pre_smooth, post_smooth, coarsest_smooth);
                self.z.copy_from_slice(&self.levels[0].x);
            }
            PrecondMode::Jacobi => {
                let lvl = &self.levels[0];
                for i in 0..n {
                    self.z[i] =
                        if lvl.fluid[i] != 0 && lvl.diag[i] > 1e-30 { self.r[i] / lvl.diag[i] } else { 0.0 };
                }
            }
            PrecondMode::Identity => {
                let lvl = &self.levels[0];
                for i in 0..n {
                    self.z[i] = if lvl.fluid[i] != 0 { self.r[i] } else { 0.0 };
                }
            }
        }
        project_nullspace_buf(&self.levels[0].fluid, &self.pure_neumann_components, &mut self.z);
    }

    fn max_scaled_residual(&self, r: &[f64]) -> f64 {
        let mut m = 0.0_f64;
        for (i, (&val, &fl)) in r.iter().zip(self.levels[0].fluid.iter()).enumerate() {
            if fl != 0 {
                let a = val.abs();
                let scaled = a / self.pitch_finest[i];
                m = nan_max(m, a.max(scaled));
            }
        }
        m
    }
}

#[derive(Clone, Copy)]
enum PrecondMode {
    Multigrid { pre_smooth: usize, post_smooth: usize, coarsest_smooth: usize },
    Jacobi,
    Identity,
}

/// Physical and solver parameters for [`OctreeFluidState`].
#[derive(Clone, Copy, Debug)]
pub struct OctreeFluidParams {
    /// Kinematic viscosity `nu`, `m^2/s`.
    pub nu: f64,
    /// Thermal diffusivity `kappa`, `m^2/s`.
    pub kappa: f64,
    /// Gravitational acceleration magnitude `g`, `m/s^2` (buoyancy acts in `+z`).
    pub gravity: f64,
    /// Thermal expansion coefficient `beta`, `1/K`.
    pub beta: f64,
    /// Reference background density `rho_0`, `kg/m^3`.
    pub rho0: f64,
    /// Optional Helmholtz coefficient `lambda <= 0`.
    pub helmholtz_lambda: f64,
    /// Optional vertical hydrostatic temperature reference $\theta_{\text{ref}}(z)$.
    pub hydrostatic_ref: HydrostaticReference,
    /// Conservative flux-form advection scheme (default: `TvdVanLeer`).
    pub advect_scheme: AdvectionScheme,
    /// Pressure linear solver configuration.
    pub solver: OctreeSolverKind,
    /// Thermal boundary conditions on outer domain walls.
    pub thermal_bc: DomainThermalBoundaries,
    /// Enforce tangential no-slip (`true`) or free-slip (`false`) on closed walls.
    pub no_slip: bool,
    /// Per-face tangential velocity boundary condition overrides (default: inherit `no_slip`).
    pub wall_slip: DomainWallSlip,
    /// Time integration scheme (default: `ForwardEuler`).
    pub time_integrator: TimeIntegrator,
    /// Projection / buoyancy control arm (`None` in production).
    pub control: OctreeProjectionControl,
}

impl Default for OctreeFluidParams {
    fn default() -> Self {
        Self {
            nu: 1.5e-5,
            kappa: 2.1e-5,
            gravity: crate::constants::LOCAL_GRAVITY,
            beta: 1.0 / 293.15,
            rho0: 1.204,
            helmholtz_lambda: 0.0,
            hydrostatic_ref: HydrostaticReference::None,
            advect_scheme: AdvectionScheme::TvdVanLeer,
            solver: OctreeSolverKind::default(),
            thermal_bc: DomainThermalBoundaries::adiabatic(),
            no_slip: true,
            wall_slip: DomainWallSlip::default(),
            time_integrator: TimeIntegrator::ForwardEuler,
            control: OctreeProjectionControl::None,
        }
    }
}

impl OctreeFluidParams {
    /// Validates physical and solver parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or out of range.
    pub fn validate(&self) -> Result<(), FluidError> {
        for (name, val) in [
            ("nu", self.nu),
            ("kappa", self.kappa),
            ("gravity", self.gravity),
            ("beta", self.beta),
            ("rho0", self.rho0),
            ("helmholtz_lambda", self.helmholtz_lambda),
        ] {
            if !val.is_finite() {
                return Err(FluidError::InvalidParams(format!("{name} must be finite, got {val}")));
            }
        }
        if self.nu < 0.0 || self.kappa < 0.0 {
            return Err(FluidError::InvalidParams("nu and kappa must be >= 0".into()));
        }
        if self.rho0 <= 0.0 {
            return Err(FluidError::InvalidParams("rho0 must be > 0".into()));
        }
        if self.helmholtz_lambda > 0.0 {
            return Err(FluidError::InvalidParams("helmholtz_lambda must be <= 0.0".into()));
        }
        self.hydrostatic_ref.validate()?;
        self.solver.validate()?;
        self.thermal_bc.validate()?;
        if self.helmholtz_lambda != 0.0 && self.time_integrator != TimeIntegrator::ForwardEuler {
            return Err(FluidError::InvalidParams(
                "non-zero helmholtz_lambda is only supported with TimeIntegrator::ForwardEuler".into(),
            ));
        }
        Ok(())
    }
}

/// Per-step diagnostics returned by [`OctreeFluidState::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeStepReport {
    /// Maximum directional Courant number prior to advection.
    pub courant: f64,
    /// Maximum `|div u*|` prior to pressure projection, `1/s`.
    pub max_div_before: f64,
    /// Maximum `|div u|` after pressure projection, `1/s`.
    pub max_div_after: f64,
    /// Pressure linear solver diagnostics.
    pub pressure: PressureStats,
}

/// Uniform MAC face velocity buffers `(u, v, w)` exported from a fully refined octree.
pub type UniformMacVelocities = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Adaptive 2:1 balanced octree fluid state with well-balanced buoyancy and MGPCG projection.
#[derive(Clone, Debug)]
pub struct OctreeFluidState {
    /// Poisson–Helmholtz operator and face geometry.
    pub op: OctreePoissonOperator,
    /// Prebuilt nested octree multigrid hierarchy.
    pub mg: OctreeMgHierarchy,
    /// Physical and numerical parameters.
    pub params: OctreeFluidParams,
    /// Normal velocity $u_f$ on every staggered face, m/s.
    pub face_vel: Vec<f64>,
    /// Cell-centred temperature anomaly $\theta = T - T_0$, K.
    pub theta: Vec<f64>,
    /// Cell-centred kinematic pressure perturbation $p' / \rho_0$, `m^2/s^2`.
    pub p: Vec<f64>,
}

impl OctreeFluidState {
    /// Creates a quiescent octree fluid state (`u = 0, theta = 0, p = 0`) on `grid`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `params` fail validation or `mask` mismatches `grid`.
    pub fn new(
        grid: OctreeGrid,
        mask_opt: Option<OctreeSolidMask>,
        params: OctreeFluidParams,
    ) -> Result<Self, FluidError> {
        params.validate()?;
        let faces = grid.build_faces();
        let mask = match mask_opt {
            Some(m) => m,
            None => OctreeSolidMask::sealed_box(&grid, &faces),
        };
        let op = OctreePoissonOperator::build(grid, faces, mask, params.helmholtz_lambda, params.control)?;
        let mg = OctreeMgHierarchy::build(&op);
        let n = op.len();
        let f_count = op.faces.faces.len();
        Ok(Self { op, mg, params, face_vel: vec![0.0; f_count], theta: vec![0.0; n], p: vec![0.0; n] })
    }

    /// Creates an [`OctreeFluidState`] from a uniform [`MacGrid<f64>`] for exact 1-to-1 parity.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `grid.dims` is not a cubic power-of-two matching `OctreeDims`.
    pub fn from_uniform_mac(
        mac: &MacGrid<f64>,
        rule: BalanceRule,
        solver: OctreeSolverKind,
        control: OctreeProjectionControl,
    ) -> Result<Self, FluidError> {
        let oct_dims = super::octree::OctreeDims::from_uniform_fluid_dims(mac.dims)?;
        let grid = OctreeGrid::new_uniform(oct_dims, 0, rule, OctreeControl::None)?;
        let faces = grid.build_faces();
        let mask = OctreeSolidMask::from_uniform_mask(&grid, &faces, &mac.mask)?;
        let params = OctreeFluidParams {
            nu: mac.params.nu,
            kappa: mac.params.kappa,
            gravity: mac.params.gravity,
            beta: mac.params.beta,
            rho0: mac.params.rho0,
            helmholtz_lambda: mac.params.helmholtz_lambda,
            hydrostatic_ref: HydrostaticReference::None,
            advect_scheme: mac.params.advect_scheme,
            solver,
            thermal_bc: mac.params.thermal_bc,
            no_slip: mac.params.no_slip,
            wall_slip: mac.params.wall_slip,
            time_integrator: mac.params.time_integrator,
            control,
        };
        let mut state = Self::new(grid, Some(mask), params)?;
        for (idx, &leaf) in state.op.grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            let c = mac.dims.cell_idx(i as usize, j as usize, k as usize);
            state.theta[idx] = mac.theta[c];
            state.p[idx] = mac.p[c];
        }
        for (f_idx, face) in state.op.faces.faces.iter().enumerate() {
            state.face_vel[f_idx] =
                uniform_face_lookup(&state.op.grid, face, &mac.dims, |ax, i, j, k| match ax {
                    FaceAxis::X => mac.u[mac.dims.u_idx(i, j, k)],
                    FaceAxis::Y => mac.v[mac.dims.v_idx(i, j, k)],
                    FaceAxis::Z => mac.w[mac.dims.w_idx(i, j, k)],
                });
        }
        Ok(state)
    }

    /// Exports face velocities `(u, v, w)` back into a uniform [`MacGrid`] buffer tuple for parity
    /// comparison.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if the octree is not uniformly refined at `level == 0`.
    pub fn to_uniform_mac_velocities(&self) -> Result<UniformMacVelocities, FluidError> {
        let dims = self.op.grid.dims.to_uniform_fluid_dims()?;
        if self.op.grid.leaf_count() != dims.cell_count()
            || self.op.grid.leaves().iter().any(|l| l.level != 0)
        {
            return Err(FluidError::InvalidDims(
                "octree must be fully refined (all leaves at level 0) for uniform MAC velocity export".into(),
            ));
        }
        let mut u = vec![0.0_f64; dims.u_count()];
        let mut v = vec![0.0_f64; dims.v_count()];
        let mut w = vec![0.0_f64; dims.w_count()];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let val = self.face_vel[f_idx];
            match face.kind {
                FaceKind::BoundaryMin | FaceKind::Equal => {
                    let r = face.right_leaf.expect("right leaf present");
                    let [i, j, k] = self.op.grid.leaves()[r].coords();
                    match face.axis {
                        FaceAxis::X => u[dims.u_idx(i as usize, j as usize, k as usize)] = val,
                        FaceAxis::Y => v[dims.v_idx(i as usize, j as usize, k as usize)] = val,
                        FaceAxis::Z => w[dims.w_idx(i as usize, j as usize, k as usize)] = val,
                    }
                }
                FaceKind::BoundaryMax => {
                    let l = face.left_leaf.expect("left leaf present");
                    let [i, j, k] = self.op.grid.leaves()[l].coords();
                    match face.axis {
                        FaceAxis::X => u[dims.u_idx(dims.nx, j as usize, k as usize)] = val,
                        FaceAxis::Y => v[dims.v_idx(i as usize, dims.ny, k as usize)] = val,
                        FaceAxis::Z => w[dims.w_idx(i as usize, j as usize, dims.nz)] = val,
                    }
                }
                FaceKind::FineSubFace { .. } => unreachable!(),
            }
        }
        Ok((u, v, w))
    }

    /// Seeds a spherical temperature anomaly `theta += delta_theta` inside `radius` around `centre`.
    ///
    /// Ignores calls with non-finite `centre`, `radius`, or `delta_theta`, or negative `radius`.
    pub fn add_thermal_blob(&mut self, centre: Vec3, radius: f64, delta_theta: f64) {
        if !centre.x.is_finite()
            || !centre.y.is_finite()
            || !centre.z.is_finite()
            || !radius.is_finite()
            || radius < 0.0
            || !delta_theta.is_finite()
        {
            return;
        }
        let r2 = radius * radius;
        for (i, &leaf) in self.op.grid.leaves().iter().enumerate() {
            if self.op.fluid[i] == 0 {
                continue;
            }
            let d = leaf.centre(&self.op.grid.dims) - centre;
            if d.x * d.x + d.y * d.y + d.z * d.z <= r2 {
                self.theta[i] += delta_theta;
            }
        }
    }

    /// Total scalar integral $\sum_{\text{fluid}} V_i \theta_i$.
    #[must_use]
    pub fn scalar_mass(&self) -> f64 {
        self.theta
            .iter()
            .zip(self.op.vol.iter())
            .zip(self.op.fluid.iter())
            .filter(|&((_, _), &fl)| fl != 0)
            .map(|((&th, &v), _)| th * v)
            .sum()
    }

    /// Total perturbation scalar integral $\sum_{\text{fluid}} V_i (\theta_i - \theta_{\text{ref}}(z_i))$.
    #[must_use]
    pub fn perturbation_scalar_mass(&self) -> f64 {
        let dims = &self.op.grid.dims;
        let href = self.params.hydrostatic_ref;
        self.op
            .grid
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.op.fluid[i] != 0)
            .map(|(i, leaf)| self.op.vol[i] * (self.theta[i] - href.eval(leaf.centre(dims).z)))
            .sum()
    }

    /// Maximum velocity magnitude across all faces, m/s.
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        self.face_vel.iter().fold(0.0_f64, |acc, &v| nan_max(acc, v.abs()))
    }

    /// Applies well-balanced Boussinesq buoyancy acceleration `u_f += dt * b_f` onto open faces.
    pub fn apply_buoyancy(&mut self, dt: f64) {
        let g_beta = self.params.gravity * self.params.beta;
        if g_beta == 0.0 || dt == 0.0 {
            return;
        }
        for f_idx in 0..self.op.faces.faces.len() {
            let b_f = self.face_buoyancy(f_idx);
            if b_f != 0.0 {
                self.face_vel[f_idx] += dt * b_f;
            }
        }
    }

    #[inline]
    fn face_buoyancy(&self, f_idx: usize) -> f64 {
        let g_beta = self.params.gravity * self.params.beta;
        if g_beta == 0.0 || self.op.mask.open_frac[f_idx] <= 0.0 {
            return 0.0;
        }
        let face = &self.op.faces.faces[f_idx];
        let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
            return 0.0;
        };
        if self.op.fluid[l] == 0 || self.op.fluid[r] == 0 {
            return 0.0;
        }
        if self.params.control == OctreeProjectionControl::NonWellBalancedBuoyancyControl {
            // Failing control: applies z-face-only raw buoyancy without T-junction (z_R - z_L)/Delta_f
            // consistency and without hydrostatic background subtraction.
            if face.axis == FaceAxis::Z {
                return g_beta * 0.5 * (self.theta[l] + self.theta[r]);
            }
            return 0.0;
        }
        let leaves = self.op.grid.leaves();
        let dims = &self.op.grid.dims;
        let z_l = leaves[l].centre(dims).z;
        let z_r = leaves[r].centre(dims).z;
        let dz = z_r - z_l;
        if dz == 0.0 {
            return 0.0;
        }
        let th_l = self.theta[l] - self.params.hydrostatic_ref.eval(z_l);
        let th_r = self.theta[r] - self.params.hydrostatic_ref.eval(z_r);
        let th_face = 0.5 * (th_l + th_r);
        g_beta * th_face * (dz / self.op.face_delta[f_idx])
    }

    /// Projects `self.face_vel` to be discretely divergence-free using the octree pressure solver.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` is invalid or the linear solve fails validation.
    pub fn project(&mut self, dt: f64) -> Result<PressureStats, FluidError> {
        if self.params.control == OctreeProjectionControl::SkipProjectionControl {
            return Ok(PressureStats::default());
        }
        let rhs = self.op.build_projection_rhs(&self.face_vel, dt)?;
        self.p.fill(0.0);
        let stats = self.mg.solve(&self.op, &mut self.p, &rhs, self.params.solver)?;
        self.op.apply_pressure_gradient(&self.p, dt, &mut self.face_vel)?;
        Ok(stats)
    }

    /// Computes maximum `|div u|` across all fluid cells, `1/s`.
    #[must_use]
    pub fn max_divergence(&self) -> f64 {
        let div = self.op.compute_divergence(&self.face_vel).expect("face_vel len matches topology");
        div.iter()
            .zip(self.op.fluid.iter())
            .filter(|&(_, &fl)| fl != 0)
            .fold(0.0_f64, |acc, (&d, _)| nan_max(acc, d.abs()))
    }

    /// Advances the octree fluid state by one step of duration `dt` seconds:
    /// conservative scalar advection/diffusion, staggered/conservative momentum advection/viscosity,
    /// well-balanced face buoyancy, and MGPCG projection under `params.time_integrator`.
    ///
    /// # Errors
    /// Returns [`FluidError`] if `dt` violates CFL/diffusion limits or pressure projection fails.
    pub fn step(&mut self, dt: f64) -> Result<OctreeStepReport, FluidError> {
        let courant = self.check_stability(dt)?;
        match self.params.time_integrator {
            TimeIntegrator::ForwardEuler => {
                let mut theta_next = vec![0.0_f64; self.op.len()];
                self.advect_diffuse_scalar_into(dt, &mut theta_next);
                self.theta = theta_next;

                let mut vel_next = vec![0.0_f64; self.op.faces.faces.len()];
                self.advect_diffuse_momentum_and_buoyancy_into(dt, &mut vel_next);
                self.face_vel = vel_next;

                let max_div_before = self.max_divergence();
                let pressure = self.project(dt)?;
                let max_div_after = self.max_divergence();
                Ok(OctreeStepReport { courant, max_div_before, max_div_after, pressure })
            }
            TimeIntegrator::SspRk2 => {
                let theta0 = self.theta.clone();
                let vel0 = self.face_vel.clone();

                // Stage 1: q^(1) = P(q^n + dt * L(q^n)).
                self.unprojected_simultaneous_substep(dt);
                let _ = self.project(dt)?;

                // Stage 2: q^(n+1) = P(0.5 * q^n + 0.5 * (q^(1) + dt * L(q^(1)))).
                self.unprojected_simultaneous_substep(dt);
                blend_state(&mut self.theta, &theta0, 0.5, 0.5);
                blend_state(&mut self.face_vel, &vel0, 0.5, 0.5);
                let max_div_before = self.max_divergence();
                let pressure = self.project(dt)?;
                let max_div_after = self.max_divergence();
                Ok(OctreeStepReport { courant, max_div_before, max_div_after, pressure })
            }
            TimeIntegrator::SspRk3 => {
                let theta0 = self.theta.clone();
                let vel0 = self.face_vel.clone();

                // Stage 1: q^(1) = P(q^n + dt * L(q^n)).
                self.unprojected_simultaneous_substep(dt);
                let _ = self.project(dt)?;

                // Stage 2: q^(2) = P(3/4 * q^n + 1/4 * (q^(1) + dt * L(q^(1)))).
                self.unprojected_simultaneous_substep(dt);
                blend_state(&mut self.theta, &theta0, 0.75, 0.25);
                blend_state(&mut self.face_vel, &vel0, 0.75, 0.25);
                let _ = self.project(dt)?;

                // Stage 3: q^(n+1) = P(1/3 * q^n + 2/3 * (q^(2) + dt * L(q^(2)))).
                self.unprojected_simultaneous_substep(dt);
                blend_state(&mut self.theta, &theta0, 1.0 / 3.0, 2.0 / 3.0);
                blend_state(&mut self.face_vel, &vel0, 1.0 / 3.0, 2.0 / 3.0);
                let max_div_before = self.max_divergence();
                let pressure = self.project(dt)?;
                let max_div_after = self.max_divergence();
                Ok(OctreeStepReport { courant, max_div_before, max_div_after, pressure })
            }
        }
    }

    fn unprojected_simultaneous_substep(&mut self, dt: f64) {
        let mut theta_next = vec![0.0_f64; self.op.len()];
        let mut vel_next = vec![0.0_f64; self.op.faces.faces.len()];
        self.advect_diffuse_scalar_into(dt, &mut theta_next);
        self.advect_diffuse_momentum_and_buoyancy_into(dt, &mut vel_next);
        self.theta = theta_next;
        self.face_vel = vel_next;
    }

    fn check_stability(&self, dt: f64) -> Result<f64, FluidError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(FluidError::InvalidParams(format!("dt must be positive and finite, got {dt}")));
        }
        let n = self.op.len();
        let mut max_axis_flux = vec![[0.0_f64; 3]; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 || matches!(face.kind, FaceKind::FineSubFace { .. }) {
                continue;
            }
            let ax = face.axis.index();
            let flux = self.face_vel[f_idx].abs() * face.area;
            if let Some(l) = face.left_leaf
                && self.op.fluid[l] != 0
            {
                max_axis_flux[l][ax] = nan_max(max_axis_flux[l][ax], flux);
            }
            if let Some(r) = face.right_leaf
                && self.op.fluid[r] != 0
            {
                max_axis_flux[r][ax] = nan_max(max_axis_flux[r][ax], flux);
            }
        }
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            if let FaceKind::FineSubFace { coarse_side, .. } = face.kind {
                let ax = face.axis.index();
                let flux = self.face_vel[f_idx].abs() * face.area;
                let fine_leaf = match coarse_side {
                    CoarseSide::Left => face.right_leaf,
                    CoarseSide::Right => face.left_leaf,
                };
                if let Some(fl_leaf) = fine_leaf
                    && self.op.fluid[fl_leaf] != 0
                {
                    max_axis_flux[fl_leaf][ax] = nan_max(max_axis_flux[fl_leaf][ax], flux);
                }
            }
        }
        for tj in &self.op.faces.t_junctions {
            if self.op.fluid[tj.coarse_leaf] == 0 {
                continue;
            }
            let ax = tj.axis.index();
            let mut sum_flux = 0.0_f64;
            for &fi in &tj.fine_faces {
                if self.op.mask.open_frac[fi] > 0.0 {
                    sum_flux += self.face_vel[fi].abs() * self.op.faces.faces[fi].area;
                }
            }
            max_axis_flux[tj.coarse_leaf][ax] = nan_max(max_axis_flux[tj.coarse_leaf][ax], sum_flux);
        }

        let mut max_c = 0.0_f64;
        for i in 0..n {
            if self.op.fluid[i] == 0 {
                continue;
            }
            let sum_flux = max_axis_flux[i][0] + max_axis_flux[i][1] + max_axis_flux[i][2];
            let c = dt * sum_flux / self.op.vol[i];
            max_c = nan_max(max_c, c);
        }
        if !max_c.is_finite() || max_c >= super::MAX_DIRECTIONAL_COURANT {
            return Err(FluidError::CflExceeded { courant: max_c, limit: super::MAX_DIRECTIONAL_COURANT });
        }
        let diff_max = nan_max(self.params.nu, self.params.kappa);
        if diff_max > 0.0 {
            let h_min = self.op.grid.dims.finest_pitch();
            let diff_num = dt * diff_max / (h_min * h_min);
            let limit = 0.5 / 3.0;
            if diff_num >= limit {
                return Err(FluidError::DiffusionLimitExceeded { diffusion: diff_num, limit });
            }
        }
        Ok(max_c)
    }

    fn build_leaf_equal_faces(&self) -> Vec<[[Option<usize>; 2]; 3]> {
        let mut leaf_faces = vec![[[None; 2]; 3]; self.op.len()];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let ax = face.axis.index();
            match face.kind {
                FaceKind::BoundaryMin => {
                    if let Some(r) = face.right_leaf {
                        leaf_faces[r][ax][0] = Some(f_idx);
                    }
                }
                FaceKind::BoundaryMax => {
                    if let Some(l) = face.left_leaf {
                        leaf_faces[l][ax][1] = Some(f_idx);
                    }
                }
                FaceKind::Equal => {
                    if let Some(l) = face.left_leaf {
                        leaf_faces[l][ax][1] = Some(f_idx);
                    }
                    if let Some(r) = face.right_leaf {
                        leaf_faces[r][ax][0] = Some(f_idx);
                    }
                }
                FaceKind::FineSubFace { .. } => {}
            }
        }
        leaf_faces
    }

    fn advect_diffuse_scalar_into(&self, dt: f64, out_theta: &mut [f64]) {
        let n = self.op.len();
        let kappa = self.params.kappa;
        let has_vel = self.face_vel.iter().any(|&u| u != 0.0);
        if !has_vel && kappa == 0.0 {
            out_theta.copy_from_slice(&self.theta);
            return;
        }
        let mut net_flux = vec![0.0_f64; n];
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();
        let leaf_faces = if has_vel { self.build_leaf_equal_faces() } else { Vec::new() };
        let grad = if has_vel && !self.op.faces.t_junctions.is_empty() {
            self.reconstruct_limited_scalar_gradients()
        } else {
            Vec::new()
        };

        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let a_f = self.op.mask.open_frac[f_idx];
            match face.kind {
                FaceKind::BoundaryMin => {
                    if kappa > 0.0
                        && let Some(r) = face.right_leaf
                        && self.op.fluid[r] != 0
                    {
                        let bc = wall_thermal_bc(&self.params.thermal_bc, face.axis, false);
                        let flux = face.area
                            * boundary_thermal_flux(bc, self.theta[r], kappa, leaves[r].pitch(dims), true);
                        net_flux[r] -= flux;
                    }
                }
                FaceKind::BoundaryMax => {
                    if kappa > 0.0
                        && let Some(l) = face.left_leaf
                        && self.op.fluid[l] != 0
                    {
                        let bc = wall_thermal_bc(&self.params.thermal_bc, face.axis, true);
                        let flux = face.area
                            * boundary_thermal_flux(bc, self.theta[l], kappa, leaves[l].pitch(dims), false);
                        net_flux[l] += flux;
                    }
                }
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    if a_f <= 0.0 {
                        continue;
                    }
                    let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                        continue;
                    };
                    if self.op.fluid[l] == 0 || self.op.fluid[r] == 0 {
                        continue;
                    }
                    let u_f = self.face_vel[f_idx];
                    let adv_flux = if u_f != 0.0 {
                        let vel_eff = a_f * u_f;
                        let ax = face.axis.index();
                        if face.kind == FaceKind::Equal
                            && let (Some(f_ll), Some(f_rr)) = (leaf_faces[l][ax][0], leaf_faces[r][ax][1])
                        {
                            let open_ll = self.op.faces.faces[f_ll].kind == FaceKind::Equal
                                && self.op.mask.open_frac[f_ll] > 0.0;
                            let open_rr = self.op.faces.faces[f_rr].kind == FaceKind::Equal
                                && self.op.mask.open_frac[f_rr] > 0.0;
                            let q_l = self.theta[l];
                            let q_r = self.theta[r];
                            let q_ll = if open_ll {
                                let ll = self.op.faces.faces[f_ll].left_leaf.expect("Equal left_leaf");
                                self.theta[ll]
                            } else {
                                q_l
                            };
                            let q_rr = if open_rr {
                                let rr = self.op.faces.faces[f_rr].right_leaf.expect("Equal right_leaf");
                                self.theta[rr]
                            } else {
                                q_r
                            };
                            let q_face = tvd_face_value(
                                q_ll,
                                q_l,
                                q_r,
                                q_rr,
                                open_ll,
                                open_rr,
                                vel_eff,
                                self.params.advect_scheme,
                            );
                            vel_eff * face.area * q_face
                        } else {
                            let lo = self.theta[l].min(self.theta[r]);
                            let hi = self.theta[l].max(self.theta[r]);
                            let th_face = if u_f >= 0.0 {
                                let d = face.centre - leaves[l].centre(dims);
                                (self.theta[l] + grad[l].dot(d)).clamp(lo, hi)
                            } else {
                                let d = face.centre - leaves[r].centre(dims);
                                (self.theta[r] + grad[r].dot(d)).clamp(lo, hi)
                            };
                            vel_eff * face.area * th_face
                        }
                    } else {
                        0.0
                    };
                    let diff_flux = -kappa * self.op.face_trans[f_idx] * (self.theta[r] - self.theta[l]);
                    let flux = adv_flux + diff_flux;
                    net_flux[l] += flux;
                    net_flux[r] -= flux;
                }
            }
        }

        for i in 0..n {
            out_theta[i] =
                if self.op.fluid[i] != 0 { self.theta[i] - dt * net_flux[i] / self.op.vol[i] } else { 0.0 };
        }
    }

    fn reconstruct_limited_scalar_gradients(&self) -> Vec<Vec3> {
        let n = self.op.len();
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();
        let mut num = vec![Vec3::ZERO; n];
        let mut den = vec![Vec3::ZERO; n];
        let mut min_nb = self.theta.clone();
        let mut max_nb = self.theta.clone();

        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                continue;
            }
            let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                continue;
            };
            if self.op.fluid[l] == 0 || self.op.fluid[r] == 0 {
                continue;
            }
            let d = leaves[r].centre(dims) - leaves[l].centre(dims);
            let d2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if d2 <= 1e-30 {
                continue;
            }
            let df = self.theta[r] - self.theta[l];
            let w = 1.0 / d2;
            num[l] = num[l] + d * (w * df);
            den[l] = den[l] + Vec3::new(w * d.x * d.x, w * d.y * d.y, w * d.z * d.z);
            num[r] = num[r] + d * (w * df);
            den[r] = den[r] + Vec3::new(w * d.x * d.x, w * d.y * d.y, w * d.z * d.z);
            min_nb[l] = min_nb[l].min(self.theta[r]);
            max_nb[l] = max_nb[l].max(self.theta[r]);
            min_nb[r] = min_nb[r].min(self.theta[l]);
            max_nb[r] = max_nb[r].max(self.theta[l]);
        }

        let mut grad = vec![Vec3::ZERO; n];
        for i in 0..n {
            if self.op.fluid[i] == 0 {
                continue;
            }
            let g = Vec3::new(
                if den[i].x > 1e-20 { num[i].x / den[i].x } else { 0.0 },
                if den[i].y > 1e-20 { num[i].y / den[i].y } else { 0.0 },
                if den[i].z > 1e-20 { num[i].z / den[i].z } else { 0.0 },
            );
            let half_h = 0.5 * leaves[i].pitch(dims);
            let th_i = self.theta[i];
            let mut alpha = 1.0_f64;
            for &(dx, dy, dz) in &[
                (half_h, 0.0, 0.0),
                (-half_h, 0.0, 0.0),
                (0.0, half_h, 0.0),
                (0.0, -half_h, 0.0),
                (0.0, 0.0, half_h),
                (0.0, 0.0, -half_h),
            ] {
                let df = g.x * dx + g.y * dy + g.z * dz;
                if df > 0.0 && th_i + df > max_nb[i] {
                    alpha = alpha.min(((max_nb[i] - th_i) / df).max(0.0));
                } else if df < 0.0 && th_i + df < min_nb[i] {
                    alpha = alpha.min(((min_nb[i] - th_i) / df).max(0.0));
                }
            }
            grad[i] = g * alpha;
        }
        grad
    }

    fn advect_diffuse_momentum_and_buoyancy_into(&self, dt: f64, out_vel: &mut [f64]) {
        let f_count = self.op.faces.faces.len();
        if self.params.control == OctreeProjectionControl::OmitMomentumTermsControl {
            for f_idx in 0..f_count {
                out_vel[f_idx] = if self.op.mask.open_frac[f_idx] <= 0.0 {
                    0.0
                } else {
                    self.face_vel[f_idx] + dt * self.face_buoyancy(f_idx)
                };
            }
            return;
        }

        let has_vel = self.face_vel.iter().any(|&u| u != 0.0);
        if !has_vel {
            for f_idx in 0..f_count {
                out_vel[f_idx] =
                    if self.op.mask.open_frac[f_idx] <= 0.0 { 0.0 } else { dt * self.face_buoyancy(f_idx) };
            }
            return;
        }

        let leaf_faces = self.build_leaf_equal_faces();
        let du_cell_fallback =
            if !self.op.faces.t_junctions.is_empty() { Some(self.collocated_du_cell(dt)) } else { None };

        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            if self.op.mask.open_frac[f_idx] <= 0.0 {
                out_vel[f_idx] = 0.0;
                continue;
            }
            if matches!(face.kind, FaceKind::BoundaryMin | FaceKind::BoundaryMax) {
                out_vel[f_idx] = self.face_vel[f_idx];
                continue;
            }
            let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                out_vel[f_idx] = 0.0;
                continue;
            };
            if self.op.fluid[l] == 0 || self.op.fluid[r] == 0 {
                out_vel[f_idx] = 0.0;
                continue;
            }
            let buoy = self.face_buoyancy(f_idx);
            if let Some(vel_mom) = self.staggered_mac_momentum_step(f_idx, face, &leaf_faces, dt, buoy) {
                out_vel[f_idx] = vel_mom;
            } else if let Some(ref du_cell) = du_cell_fallback {
                let du_avg = (du_cell[l] + du_cell[r]) * 0.5;
                let comp = match face.axis {
                    FaceAxis::X => du_avg.x,
                    FaceAxis::Y => du_avg.y,
                    FaceAxis::Z => du_avg.z,
                };
                out_vel[f_idx] = self.face_vel[f_idx] + comp + dt * buoy;
            } else {
                out_vel[f_idx] = self.face_vel[f_idx] + dt * buoy;
            }
        }
    }

    /// Evaluates the exact staggered MAC momentum advection + viscous Laplacian + buoyancy update
    /// for an equal-level interior face whose 6-stencil neighbours sit at the same octree level.
    fn staggered_mac_momentum_step(
        &self,
        f_idx: usize,
        face: &OctreeFace,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
        dt: f64,
        buoy: f64,
    ) -> Option<f64> {
        if face.kind != FaceKind::Equal {
            return None;
        }
        let l = face.left_leaf?;
        let r = face.right_leaf?;
        let ax = face.axis.index();
        let uc = self.face_vel[f_idx];
        let faces = &self.op.faces.faces;
        let open_frac = &self.op.mask.open_frac;

        // Longitudinal (-ax / +ax) stencil.
        let f_m = leaf_faces[l][ax][0]?;
        let f_p = leaf_faces[r][ax][1]?;
        let u_m = self.face_vel[f_m];
        let u_p = self.face_vel[f_p];
        let open_m = open_frac[f_m] > 0.0;
        let open_p = open_frac[f_p] > 0.0;

        let (open_m2, u_m2) = if let Some(l_m) = faces[f_m].left_leaf {
            let f_m2 = leaf_faces[l_m][ax][0]?;
            (open_frac[f_m2] > 0.0, self.face_vel[f_m2])
        } else {
            (false, 0.0)
        };
        let (open_p2, u_p2) = if let Some(r_p) = faces[f_p].right_leaf {
            let f_p2 = leaf_faces[r_p][ax][1]?;
            (open_frac[f_p2] > 0.0, self.face_vel[f_p2])
        } else {
            (false, 0.0)
        };

        let scheme = self.params.advect_scheme;
        let u_cell_l = 0.5 * (u_m + uc);
        let u_cell_r = 0.5 * (uc + u_p);
        let fx_l = u_cell_l * tvd_face_value(u_m2, u_m, uc, u_p, open_m2, open_p, u_cell_l, scheme);
        let fx_r = u_cell_r * tvd_face_value(u_m, uc, u_p, u_p2, open_m, open_p2, u_cell_r, scheme);

        // Transverse directions (`t1`, `t2`).
        let [t1, t2] = face.axis.transverse_axes();
        let (ft1_l, ft1_r, sum_t1) = self.transverse_mac_fluxes(l, r, ax, t1, uc, leaf_faces)?;
        let (ft2_l, ft2_r, sum_t2) = self.transverse_mac_fluxes(l, r, ax, t2, uc, leaf_faces)?;

        let h = self.op.grid.leaves()[l].pitch(&self.op.grid.dims);
        let inv_h = 1.0 / h;
        let adv = (fx_r - fx_l + ft1_r - ft1_l + ft2_r - ft2_l) * inv_h;
        let lap = (u_m + u_p + sum_t1 + sum_t2 - 6.0 * uc) * (inv_h * inv_h);
        Some(uc + dt * (self.params.nu * lap - adv + buoy))
    }

    fn transverse_mac_fluxes(
        &self,
        l: usize,
        r: usize,
        ax: usize,
        t_ax: usize,
        uc: f64,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
    ) -> Option<(f64, f64, f64)> {
        let (open_m, u_m, open_m2, u_m2, ve_m) =
            self.transverse_mac_side(l, r, ax, t_ax, false, uc, leaf_faces)?;
        let (open_p, u_p, open_p2, u_p2, ve_p) =
            self.transverse_mac_side(l, r, ax, t_ax, true, uc, leaf_faces)?;
        let scheme = self.params.advect_scheme;
        let ft_l = if open_m {
            ve_m * tvd_face_value(u_m2, u_m, uc, u_p, open_m2, open_p, ve_m, scheme)
        } else {
            0.0
        };
        let ft_r = if open_p {
            ve_p * tvd_face_value(u_m, uc, u_p, u_p2, open_m, open_p2, ve_p, scheme)
        } else {
            0.0
        };
        Some((ft_l, ft_r, u_m + u_p))
    }

    #[allow(clippy::too_many_arguments)]
    fn transverse_mac_side(
        &self,
        l: usize,
        r: usize,
        ax: usize,
        t_ax: usize,
        positive: bool,
        uc: f64,
        leaf_faces: &[[[Option<usize>; 2]; 3]],
    ) -> Option<(bool, f64, bool, f64, f64)> {
        let faces = &self.op.faces.faces;
        let open_frac = &self.op.mask.open_frac;
        let dir_slot = usize::from(positive);
        let fl = leaf_faces[l][t_ax][dir_slot]?;
        let fr = leaf_faces[r][t_ax][dir_slot]?;
        let bdry_kind = if positive { FaceKind::BoundaryMax } else { FaceKind::BoundaryMin };

        if faces[fl].kind == bdry_kind && faces[fr].kind == bdry_kind {
            let wf = wall_face_from_axis(t_ax, positive);
            let u_wall = if self.params.wall_slip.is_no_slip(wf, self.params.no_slip) { -uc } else { uc };
            return Some((false, u_wall, false, u_wall, 0.0));
        }
        if faces[fl].kind != FaceKind::Equal || faces[fr].kind != FaceKind::Equal {
            return None;
        }
        let nb_l = if positive { faces[fl].right_leaf? } else { faces[fl].left_leaf? };
        let nb_r = if positive { faces[fr].right_leaf? } else { faces[fr].left_leaf? };
        let f_nb = leaf_faces[nb_l][ax][1]?;
        if faces[f_nb].kind != FaceKind::Equal || faces[f_nb].right_leaf != Some(nb_r) {
            return None;
        }
        if open_frac[f_nb] <= 0.0 {
            let u_wall = if self.params.no_slip { -uc } else { uc };
            return Some((false, u_wall, false, u_wall, 0.0));
        }

        let u_nb = self.face_vel[f_nb];
        let ve = 0.5 * (self.face_vel[fl] + self.face_vel[fr]);

        let fl2 = leaf_faces[nb_l][t_ax][dir_slot]?;
        let fr2 = leaf_faces[nb_r][t_ax][dir_slot]?;
        let (open_nb2, u_nb2) = if faces[fl2].kind == FaceKind::Equal && faces[fr2].kind == FaceKind::Equal {
            let nb2_l = if positive { faces[fl2].right_leaf? } else { faces[fl2].left_leaf? };
            let nb2_r = if positive { faces[fr2].right_leaf? } else { faces[fr2].left_leaf? };
            let f_nb2 = leaf_faces[nb2_l][ax][1]?;
            if faces[f_nb2].kind != FaceKind::Equal || faces[f_nb2].right_leaf != Some(nb2_r) {
                return None;
            }
            if open_frac[f_nb2] > 0.0 { (true, self.face_vel[f_nb2]) } else { (false, u_nb) }
        } else {
            (false, u_nb)
        };

        Some((true, u_nb, open_nb2, u_nb2, ve))
    }

    fn collocated_du_cell(&self, dt: f64) -> Vec<Vec3> {
        let n = self.op.len();
        let dims = &self.op.grid.dims;
        let leaves = self.op.grid.leaves();
        let nu = self.params.nu;

        let mut sum_minus = vec![[0.0_f64; 3]; n];
        let mut sum_plus = vec![[0.0_f64; 3]; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let ax = face.axis.index();
            let flux = self.op.mask.open_frac[f_idx] * face.area * self.face_vel[f_idx];
            if let Some(r) = face.right_leaf
                && self.op.fluid[r] != 0
            {
                sum_minus[r][ax] += flux;
            }
            if let Some(l) = face.left_leaf
                && self.op.fluid[l] != 0
            {
                sum_plus[l][ax] += flux;
            }
        }
        let mut u_cell = vec![Vec3::ZERO; n];
        for i in 0..n {
            if self.op.fluid[i] == 0 {
                continue;
            }
            let h = leaves[i].pitch(dims);
            let inv_area = 1.0 / (h * h);
            u_cell[i] = Vec3::new(
                0.5 * (sum_minus[i][0] + sum_plus[i][0]) * inv_area,
                0.5 * (sum_minus[i][1] + sum_plus[i][1]) * inv_area,
                0.5 * (sum_minus[i][2] + sum_plus[i][2]) * inv_area,
            );
        }

        let mut net_mom = vec![Vec3::ZERO; n];
        for (f_idx, face) in self.op.faces.faces.iter().enumerate() {
            let a_f = self.op.mask.open_frac[f_idx];
            match face.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => {
                    let wf = wall_face_from_axis(face.axis.index(), face.kind == FaceKind::BoundaryMax);
                    if nu > 0.0 && a_f <= 0.0 && self.params.wall_slip.is_no_slip(wf, self.params.no_slip) {
                        let adj = face.left_leaf.or(face.right_leaf).expect("boundary adj");
                        if self.op.fluid[adj] != 0 {
                            let mut drag = u_cell[adj] * (nu * face.area / (0.5 * leaves[adj].pitch(dims)));
                            match face.axis {
                                FaceAxis::X => drag.x = 0.0,
                                FaceAxis::Y => drag.y = 0.0,
                                FaceAxis::Z => drag.z = 0.0,
                            }
                            net_mom[adj] = net_mom[adj] + drag;
                        }
                    }
                }
                FaceKind::Equal | FaceKind::FineSubFace { .. } => {
                    let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
                        continue;
                    };
                    if a_f <= 0.0 {
                        if nu > 0.0 && self.params.no_slip {
                            if self.op.fluid[l] != 0 {
                                let drag = u_cell[l] * (nu * face.area / (0.5 * leaves[l].pitch(dims)));
                                net_mom[l] = net_mom[l] + drag;
                            }
                            if self.op.fluid[r] != 0 {
                                let drag = u_cell[r] * (nu * face.area / (0.5 * leaves[r].pitch(dims)));
                                net_mom[r] = net_mom[r] + drag;
                            }
                        }
                        continue;
                    }
                    if self.op.fluid[l] == 0 || self.op.fluid[r] == 0 {
                        continue;
                    }
                    let u_f = self.face_vel[f_idx];
                    let u_up = if u_f >= 0.0 { u_cell[l] } else { u_cell[r] };
                    let adv = u_up * (a_f * face.area * u_f);
                    let visc = (u_cell[r] - u_cell[l]) * (-nu * self.op.face_trans[f_idx]);
                    let flux = adv + visc;
                    net_mom[l] = net_mom[l] + flux;
                    net_mom[r] = net_mom[r] - flux;
                }
            }
        }

        let mut du_cell = vec![Vec3::ZERO; n];
        for i in 0..n {
            if self.op.fluid[i] != 0 {
                du_cell[i] = net_mom[i] * (-dt / self.op.vol[i]);
            }
        }
        du_cell
    }
}

#[inline]
fn blend_state(dst: &mut [f64], src: &[f64], w_src: f64, w_dst: f64) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = w_src * s + w_dst * (*d);
    }
}

#[inline]
const fn wall_face_from_axis(axis: usize, is_max: bool) -> WallFace {
    match (axis, is_max) {
        (0, false) => WallFace::XMin,
        (0, true) => WallFace::XMax,
        (1, false) => WallFace::YMin,
        (1, true) => WallFace::YMax,
        (2, false) => WallFace::ZMin,
        (2, true) => WallFace::ZMax,
        _ => unreachable!(),
    }
}

#[inline]
const fn wall_thermal_bc(bc: &DomainThermalBoundaries, axis: FaceAxis, is_max: bool) -> ThermalBoundary {
    match (axis, is_max) {
        (FaceAxis::X, false) => bc.x_min,
        (FaceAxis::X, true) => bc.x_max,
        (FaceAxis::Y, false) => bc.y_min,
        (FaceAxis::Y, true) => bc.y_max,
        (FaceAxis::Z, false) => bc.z_min,
        (FaceAxis::Z, true) => bc.z_max,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_csr_from_faces(
    n: usize,
    fluid: &[u8],
    vol: &[f64],
    faces: &OctreeFaces,
    open_frac: &[f64],
    face_delta: &[f64],
    face_trans: &[f64],
    dirichlet_diag: &[f64],
    helmholtz_lambda: f64,
    control: OctreeProjectionControl,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut diag = vec![0.0_f64; n];

    for i in 0..n {
        if fluid[i] != 0 {
            diag[i] = dirichlet_diag[i] - helmholtz_lambda * vol[i];
        }
    }

    let unbalanced = control == OctreeProjectionControl::UnbalancedTJunctionFluxControl;
    for (f_idx, face) in faces.faces.iter().enumerate() {
        let t_f = face_trans[f_idx];
        if t_f <= 0.0 {
            continue;
        }
        let (Some(l), Some(r)) = (face.left_leaf, face.right_leaf) else {
            continue;
        };
        if fluid[l] == 0 || fluid[r] == 0 {
            continue;
        }
        match face.kind {
            FaceKind::Equal => {
                adj[l].push((r, t_f));
                adj[r].push((l, t_f));
                diag[l] += t_f;
                diag[r] += t_f;
            }
            FaceKind::FineSubFace { coarse_side, sub_index } => {
                if !unbalanced {
                    adj[l].push((r, t_f));
                    adj[r].push((l, t_f));
                    diag[l] += t_f;
                    diag[r] += t_f;
                } else {
                    // Unbalanced control: fine side uses sub-face weight while coarse side reads only
                    // sub-face 0 scaled up to `coarse_area`, making `L` asymmetric.
                    match coarse_side {
                        CoarseSide::Left => {
                            adj[r].push((l, t_f));
                            diag[r] += t_f;
                            if sub_index == 0 {
                                let t_c = open_frac[f_idx] * 4.0 * face.area / face_delta[f_idx];
                                adj[l].push((r, t_c));
                                diag[l] += t_c;
                            }
                        }
                        CoarseSide::Right => {
                            adj[l].push((r, t_f));
                            diag[l] += t_f;
                            if sub_index == 0 {
                                let t_c = open_frac[f_idx] * 4.0 * face.area / face_delta[f_idx];
                                adj[r].push((l, t_c));
                                diag[r] += t_c;
                            }
                        }
                    }
                }
            }
            FaceKind::BoundaryMin | FaceKind::BoundaryMax => {}
        }
    }

    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n * 6);
    let mut edge_weight = Vec::with_capacity(n * 6);
    row_ptr.push(0);
    for row in &mut adj {
        row.sort_unstable_by_key(|e| e.0);
        // Merge duplicate edges if any exist.
        let mut merged_end = 0usize;
        for k in 0..row.len() {
            if merged_end > 0 && row[merged_end - 1].0 == row[k].0 {
                row[merged_end - 1].1 += row[k].1;
            } else {
                row[merged_end] = row[k];
                merged_end += 1;
            }
        }
        row.truncate(merged_end);
        for &(c, w) in row.iter() {
            col_idx.push(c);
            edge_weight.push(w);
        }
        row_ptr.push(col_idx.len());
    }

    (row_ptr, col_idx, edge_weight, diag)
}

fn find_pure_neumann_components(
    n: usize,
    fluid: &[u8],
    row_ptr: &[usize],
    col_idx: &[usize],
    edge_weight: &[f64],
    dirichlet_diag: &[f64],
    helmholtz_lambda: f64,
) -> Vec<Vec<usize>> {
    if helmholtz_lambda != 0.0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        if fluid[start] == 0 || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        let mut has_dirichlet = false;
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            if dirichlet_diag[u] > 0.0 {
                has_dirichlet = true;
            }
            for k in row_ptr[u]..row_ptr[u + 1] {
                if edge_weight[k] <= 0.0 {
                    continue;
                }
                let v = col_idx[k];
                if fluid[v] != 0 && !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if !has_dirichlet {
            comps.push(comp);
        }
    }
    comps
}

fn csr_apply(
    fluid: &[u8],
    row_ptr: &[usize],
    col_idx: &[usize],
    edge_weight: &[f64],
    diag: &[f64],
    x: &[f64],
    out: &mut [f64],
) {
    for i in 0..fluid.len() {
        if fluid[i] == 0 {
            out[i] = 0.0;
            continue;
        }
        let mut sum_nb = 0.0_f64;
        for k in row_ptr[i]..row_ptr[i + 1] {
            sum_nb += edge_weight[k] * x[col_idx[k]];
        }
        out[i] = diag[i] * x[i] - sum_nb;
    }
}

fn project_nullspace_buf(fluid: &[u8], pure_neumann_components: &[Vec<usize>], buf: &mut [f64]) {
    for (i, &fl) in fluid.iter().enumerate() {
        if fl == 0 {
            buf[i] = 0.0;
        }
    }
    for comp in pure_neumann_components {
        if comp.is_empty() {
            continue;
        }
        let sum: f64 = comp.iter().map(|&idx| buf[idx]).sum();
        let mean = sum / comp.len() as f64;
        for &idx in comp {
            buf[idx] -= mean;
        }
    }
}

fn dot_fluid(a: &[f64], b: &[f64], fluid: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    for ((&va, &vb), &fl) in a.iter().zip(b.iter()).zip(fluid.iter()) {
        if fl != 0 {
            sum += va * vb;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::octree::{OctreeDims, RefinementRegion};
    use crate::fluid::{FluidGridF64, FluidParams, PressureSolver};

    fn graded_dims(max_level: u8) -> OctreeDims {
        OctreeDims::new(Vec3::ZERO, 8.0, max_level).unwrap()
    }

    fn graded_regions(dims: &OctreeDims) -> Vec<RefinementRegion> {
        vec![
            RefinementRegion::box_around(
                dims.origin
                    + Vec3::new(0.30 * dims.domain_size, 0.45 * dims.domain_size, 0.50 * dims.domain_size),
                0.15 * dims.domain_size,
                0,
            ),
            RefinementRegion::box_around(
                dims.origin
                    + Vec3::new(0.72 * dims.domain_size, 0.65 * dims.domain_size, 0.35 * dims.domain_size),
                0.18 * dims.domain_size,
                1,
            ),
        ]
    }

    fn build_graded_grid(max_level: u8) -> OctreeGrid {
        let dims = graded_dims(max_level);
        let regions = graded_regions(&dims);
        OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap()
    }

    fn obstacle_solid_mask(grid: &OctreeGrid, faces: &OctreeFaces) -> OctreeSolidMask {
        let dims = &grid.dims;
        let solid: Vec<u8> = grid
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(dims);
                let d = c - Vec3::new(4.0, 4.0, 4.0);
                u8::from(d.x.abs() < 1.1 && d.y.abs() < 1.1 && d.z.abs() < 1.1)
            })
            .collect();
        OctreeSolidMask::from_solid_cells(grid, faces, &solid).unwrap()
    }

    fn deterministic_vec(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            out.push(2.0 * u - 1.0);
        }
        out
    }

    #[test]
    fn ob1_spd_symmetry_nullspace_t_junction_flux_and_solid_walls() {
        let grid = build_graded_grid(4);
        let faces = grid.build_faces();
        assert!(!faces.t_junctions.is_empty(), "graded grid must contain T-junctions");

        let mask = obstacle_solid_mask(&grid, &faces);
        assert!(mask.solid.iter().any(|&s| s != 0), "obstacle must mark solid cells");

        let op = OctreePoissonOperator::build(
            grid.clone(),
            faces.clone(),
            mask.clone(),
            0.0,
            OctreeProjectionControl::None,
        )
        .unwrap();

        let n = op.len();
        let x = deterministic_vec(n, 101);
        let y = deterministic_vec(n, 202);
        let mut lx = vec![0.0; n];
        let mut ly = vec![0.0; n];
        op.apply(&x, &mut lx);
        op.apply(&y, &mut ly);

        let x_ly = dot_fluid(&x, &ly, &op.fluid);
        let y_lx = dot_fluid(&y, &lx, &op.fluid);
        let sym_scale = x_ly.abs().max(y_lx.abs()).max(1.0);
        let sym_err = (x_ly - y_lx).abs() / sym_scale;
        assert!(sym_err <= 1e-13, "operator symmetry error {sym_err:.3e} > 1e-13");

        let x_lx = dot_fluid(&x, &lx, &op.fluid);
        let x_norm2 = dot_fluid(&x, &x, &op.fluid);
        assert!(x_lx >= -1e-13 * x_norm2, "operator not PSD: <x, Lx> = {x_lx:.3e}");

        // Exact constant nullspace on each connected Neumann component.
        let mut ones = vec![0.0; n];
        for &idx in &op.pure_neumann_components()[0] {
            ones[idx] = 1.0;
        }
        let mut l_ones = vec![0.0; n];
        op.apply(&ones, &mut l_ones);
        let null_inf = l_ones.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(null_inf <= 1e-14, "nullspace residual {null_inf:.3e} > 1e-14");

        // Helmholtz (lambda < 0) makes operator strictly SPD.
        let op_helm = OctreePoissonOperator::build(
            grid.clone(),
            faces.clone(),
            mask.clone(),
            -0.5,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let mut lh_ones = vec![0.0; n];
        op_helm.apply(&ones, &mut lh_ones);
        let quad_h = dot_fluid(&ones, &lh_ones, &op_helm.fluid);
        assert!(quad_h > 0.0, "Helmholtz operator must be strictly SPD on constants");

        // Projection enforces T-junction exact flux conservation and zero solid normal velocity.
        let mut vel = deterministic_vec(faces.faces.len(), 303);
        let mut state =
            OctreeFluidState::new(grid.clone(), Some(mask.clone()), OctreeFluidParams::default()).unwrap();
        state.face_vel = vel.clone();
        let _ = state.project(0.05).unwrap();
        let div_after = state.max_divergence();
        assert!(div_after <= 1e-11, "post-projection divergence {div_after:.3e} > 1e-11");

        for (f_idx, &a) in state.op.mask.open_frac.iter().enumerate() {
            if a <= 0.0 {
                assert_eq!(state.face_vel[f_idx], 0.0, "solid/closed face {f_idx} has non-zero velocity");
            }
        }

        let mut worst_tj_err = 0.0_f64;
        for (tj_idx, tj) in state.op.faces.t_junctions.iter().enumerate() {
            let masked_vel: Vec<f64> =
                state.face_vel.iter().zip(state.op.mask.open_frac.iter()).map(|(&u, &a)| u * a).collect();
            let c_flux = state.op.faces.t_junction_coarse_flux(tj_idx, &masked_vel, OctreeControl::None);
            let f_sum: f64 =
                tj.fine_faces.iter().map(|&fi| masked_vel[fi] * state.op.faces.faces[fi].area).sum();
            let err = (f_sum - c_flux).abs() / f_sum.abs().max(1.0);
            assert!(err <= 1e-13, "T-junction {tj_idx} flux mismatch {err:.3e}");
        }
        // Check exact pairwise telescoping over all fluid cells: sum(D_vol u) == 0.
        let d_vol = state.op.compute_volume_divergence(&state.face_vel).unwrap();
        let sum_d_vol: f64 = d_vol.iter().sum();
        assert!(sum_d_vol.abs() <= 1e-13, "total D_vol sum = {sum_d_vol:.3e}");

        // Paired failing control: UnbalancedTJunctionFluxControl breaks symmetry and flux conservation.
        let bad_op = OctreePoissonOperator::build(
            grid,
            faces,
            mask,
            0.0,
            OctreeProjectionControl::UnbalancedTJunctionFluxControl,
        )
        .unwrap();
        bad_op.apply(&x, &mut lx);
        bad_op.apply(&y, &mut ly);
        let bad_sym = (dot_fluid(&x, &ly, &bad_op.fluid) - dot_fluid(&y, &lx, &bad_op.fluid)).abs()
            / dot_fluid(&x, &ly, &bad_op.fluid).abs().max(1.0);
        assert!(bad_sym > 1e-3, "UnbalancedTJunctionFluxControl must break symmetry, got {bad_sym:.3e}");

        for v in &mut vel {
            *v += 1.0;
        }
        let bad_d_vol = bad_op.compute_volume_divergence(&vel).unwrap();
        let bad_sum: f64 = bad_d_vol.iter().sum();
        for tj in &bad_op.faces.t_junctions {
            if bad_op.fluid[tj.coarse_leaf] == 0 {
                continue;
            }
            let f_sum: f64 = tj
                .fine_faces
                .iter()
                .map(|&fi| bad_op.mask.open_frac[fi] * bad_op.faces.faces[fi].area * vel[fi])
                .sum();
            let f0 = tj.fine_faces[0];
            let bad_c = bad_op.mask.open_frac[f0] * tj.coarse_area * vel[f0];
            worst_tj_err = worst_tj_err.max((f_sum - bad_c).abs() / f_sum.abs().max(1.0));
        }
        assert!(worst_tj_err > 1e-2 && bad_sum.abs() > 1e-2);

        // Explicit validation guards: unbalanced tree, NaN/out-of-range open_frac, and solid open_frac > 0.
        let unbal = OctreeGrid::from_regions(
            graded_dims(4),
            &graded_regions(&graded_dims(4)),
            BalanceRule::Face,
            OctreeControl::SkipBalanceControl,
        )
        .unwrap();
        let unbal_faces = unbal.build_faces();
        let unbal_mask = OctreeSolidMask::sealed_box(&unbal, &unbal_faces);
        assert!(matches!(
            OctreePoissonOperator::build(unbal, unbal_faces, unbal_mask, 0.0, OctreeProjectionControl::None),
            Err(FluidError::InvalidDims(_))
        ));

        let mut nan_mask = bad_op.mask.clone();
        nan_mask.open_frac[0] = f64::NAN;
        assert!(matches!(
            OctreePoissonOperator::build(
                bad_op.grid.clone(),
                bad_op.faces.clone(),
                nan_mask,
                0.0,
                OctreeProjectionControl::None
            ),
            Err(FluidError::InvalidParams(_))
        ));
        let mut solid_open_mask = bad_op.mask.clone();
        if let Some(sf) = bad_op.faces.faces.iter().position(|f| {
            f.left_leaf.is_some_and(|l| bad_op.fluid[l] == 0)
                || f.right_leaf.is_some_and(|r| bad_op.fluid[r] == 0)
        }) {
            solid_open_mask.open_frac[sf] = 0.5;
            assert!(matches!(
                OctreePoissonOperator::build(
                    bad_op.grid.clone(),
                    bad_op.faces.clone(),
                    solid_open_mask,
                    0.0,
                    OctreeProjectionControl::None
                ),
                Err(FluidError::InvalidParams(_))
            ));
        }

        eprintln!(
            "OB1: sym_err={sym_err:.3e}, null_inf={null_inf:.3e}, div_after={div_after:.3e}, bad_sym={bad_sym:.3e}, bad_tj={worst_tj_err:.3e}"
        );
    }

    #[test]
    fn ob2_well_balanced_hydrostatic_rest_on_graded_octree() {
        let grid = build_graded_grid(4);
        let dims = grid.dims;

        // Profile 1: Constant theta = 4.5 (without HydrostaticReference).
        // Profile 2: Linear stratification theta(z) = 1.2 + 0.65 * z (without HydrostaticReference).
        // Profile 3: Smooth quadratic stratification theta(z) = 0.5 - 0.8 * z + 0.25 * z^2 (with HydrostaticReference).
        type StratCase<'a> = (&'a str, HydrostaticReference, fn(f64) -> f64);
        let cases: [StratCase<'_>; 3] = [
            ("constant", HydrostaticReference::None, |_| 4.5),
            ("linear", HydrostaticReference::None, |z| 1.2 + 0.65 * z),
            ("quadratic", HydrostaticReference::Quadratic { c0: 0.5, c1: -0.8, c2: 0.25, z0: 0.0 }, |z| {
                0.5 - 0.8 * z + 0.25 * z * z
            }),
        ];

        for (label, href, profile) in &cases {
            let params = OctreeFluidParams {
                nu: 1.5e-5,
                kappa: 0.0,
                hydrostatic_ref: *href,
                ..OctreeFluidParams::default()
            };
            let mut state = OctreeFluidState::new(grid.clone(), None, params).unwrap();
            for (i, &leaf) in state.op.grid.leaves().iter().enumerate() {
                state.theta[i] = profile(leaf.centre(&dims).z);
            }
            for _ in 0..10 {
                let rep = state.step(0.05).unwrap();
                assert!(rep.max_div_after <= 1e-11, "{label}: div_after {:.3e}", rep.max_div_after);
            }
            let u_inf = state.max_speed();
            assert!(u_inf <= 1e-12, "{label} hydrostatic rest failed: ||u||_inf = {u_inf:.3e}");

            // Paired failing control: NonWellBalancedBuoyancyControl produces large spurious currents >> 1e-6.
            let bad_params = OctreeFluidParams {
                control: OctreeProjectionControl::NonWellBalancedBuoyancyControl,
                ..params
            };
            let mut bad_state = OctreeFluidState::new(grid.clone(), None, bad_params).unwrap();
            for (i, &leaf) in bad_state.op.grid.leaves().iter().enumerate() {
                bad_state.theta[i] = profile(leaf.centre(&dims).z);
            }
            let _ = bad_state.step(0.05).unwrap();
            let bad_u_inf = bad_state.max_speed();
            assert!(
                bad_u_inf > 1e-4,
                "{label} NonWellBalancedBuoyancyControl must produce spurious currents >> 1e-6, got {bad_u_inf:.3e}"
            );
            eprintln!("OB2 ({label}): ||u||_inf={u_inf:.3e}, bad_ctrl ||u||_inf={bad_u_inf:.3e}");
        }
    }

    #[test]
    fn ob3_mgpcg_convergence_vs_cg_and_disconnected_dirichlet_bcs() {
        // Multi-level graded octree (max_level = 5 -> finest pitch 1/32 of domain).
        let grid = build_graded_grid(5);
        let faces = grid.build_faces();
        let mask = obstacle_solid_mask(&grid, &faces);
        let op = OctreePoissonOperator::build(grid, faces, mask, 0.0, OctreeProjectionControl::None).unwrap();

        let n = op.len();
        let exact_p = deterministic_vec(n, 777);
        let mut rhs = vec![0.0; n];
        op.apply(&exact_p, &mut rhs);

        let mut mg = OctreeMgHierarchy::build(&op);
        let mut p_mg = vec![0.0; n];
        let mg_stats = mg.solve(&op, &mut p_mg, &rhs, OctreeSolverKind::default()).unwrap();
        assert!(mg_stats.residual_inf <= 1e-12, "MGPCG residual {:.3e} > 1e-12", mg_stats.residual_inf);

        // Asymmetric smoother count must be rejected to protect SPD preconditioning.
        assert!(matches!(
            mg.solve(
                &op,
                &mut p_mg,
                &rhs,
                OctreeSolverKind::Mgpcg {
                    max_iters: 16,
                    tol: 1e-12,
                    pre_smooth: 2,
                    post_smooth: 1,
                    coarsest_smooth: 12,
                },
            ),
            Err(FluidError::InvalidParams(_))
        ));

        let mut p_cg = vec![0.0; n];
        let cg_stats = mg
            .solve(&op, &mut p_cg, &rhs, OctreeSolverKind::UnpreconditionedCg { max_iters: 600, tol: 1e-12 })
            .unwrap();
        assert!(cg_stats.residual_inf <= 1e-12, "CG residual {:.3e} > 1e-12", cg_stats.residual_inf);
        assert!(
            cg_stats.iterations >= 3 * mg_stats.iterations,
            "MGPCG ({} iters) must beat unpreconditioned CG ({} iters) by >= 3x",
            mg_stats.iterations,
            cg_stats.iterations
        );

        // Control arm: Unpreconditioned CG within MGPCG's budget fails to converge to 1e-12.
        let mut p_cg_short = vec![0.0; n];
        let cg_short = mg
            .solve(
                &op,
                &mut p_cg_short,
                &rhs,
                OctreeSolverKind::UnpreconditionedCg { max_iters: mg_stats.iterations, tol: 1e-12 },
            )
            .unwrap();
        assert!(
            cg_short.residual_inf > 1e-5,
            "Unpreconditioned CG in MGPCG budget must not converge, got {:.3e}",
            cg_short.residual_inf
        );

        // Helmholtz SPD solve (lambda = -2.0 < 0.0) with MGPCG vs unpreconditioned CG.
        let op_helm = OctreePoissonOperator::build(
            op.grid.clone(),
            op.faces.clone(),
            op.mask.clone(),
            -2.0,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let mut rhs_helm = vec![0.0; n];
        op_helm.apply(&exact_p, &mut rhs_helm);
        let mut mg_helm = OctreeMgHierarchy::build(&op_helm);
        let mut p_helm_mg = vec![0.0; n];
        let helm_mg_stats =
            mg_helm.solve(&op_helm, &mut p_helm_mg, &rhs_helm, OctreeSolverKind::default()).unwrap();
        assert!(
            helm_mg_stats.residual_inf <= 1e-12,
            "Helmholtz MGPCG residual {:.3e} > 1e-12",
            helm_mg_stats.residual_inf
        );
        let mut p_helm_cg = vec![0.0; n];
        let helm_cg_stats = mg_helm
            .solve(
                &op_helm,
                &mut p_helm_cg,
                &rhs_helm,
                OctreeSolverKind::UnpreconditionedCg { max_iters: 600, tol: 1e-12 },
            )
            .unwrap();
        assert!(
            helm_cg_stats.residual_inf <= 1e-12 && helm_cg_stats.iterations >= 3 * helm_mg_stats.iterations,
            "Helmholtz MGPCG ({} iters) must beat CG ({} iters, res={:.3e})",
            helm_mg_stats.iterations,
            helm_cg_stats.iterations,
            helm_cg_stats.residual_inf
        );

        // Disconnected two-chamber fluid domain (solid wall plane at x = 4.0) + mixed Dirichlet top.
        let disc_grid = build_graded_grid(4);
        let disc_faces = disc_grid.build_faces();
        let disc_solid: Vec<u8> = disc_grid
            .leaves()
            .iter()
            .map(|l| {
                let half = 0.5 * l.pitch(&disc_grid.dims);
                let x = l.centre(&disc_grid.dims).x;
                u8::from(x + half > 3.5 && x - half < 4.5)
            })
            .collect();
        let mut bcs = DomainPressureBcs::sealed_neumann();
        bcs.z_max = OctreePressureBc::Dirichlet(0.0);
        let disc_mask =
            OctreeSolidMask::from_solid_cells_with_bcs(&disc_grid, &disc_faces, &disc_solid, bcs).unwrap();
        let disc_op = OctreePoissonOperator::build(
            disc_grid,
            disc_faces,
            disc_mask,
            0.0,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let disc_mg = OctreeMgHierarchy::build(&disc_op);
        let mut disc_state = OctreeFluidState {
            op: disc_op.clone(),
            mg: disc_mg,
            params: OctreeFluidParams::default(),
            face_vel: deterministic_vec(disc_op.faces.faces.len(), 909),
            theta: vec![0.0; disc_op.len()],
            p: vec![0.0; disc_op.len()],
        };
        let disc_rep = disc_state.project(0.05).unwrap();
        let disc_div = disc_state.max_divergence();
        assert!(disc_rep.residual_inf <= 1e-12, "disconnected Dirichlet res {:.3e}", disc_rep.residual_inf);
        assert!(disc_div <= 1e-11, "disconnected + Dirichlet divergence {disc_div:.3e} > 1e-11");

        // Also test pure Neumann disconnected chambers (two independent constant nullspaces).
        let neu_mask =
            OctreeSolidMask::from_solid_cells(&disc_state.op.grid, &disc_state.op.faces, &disc_solid)
                .unwrap();
        let neu_op = OctreePoissonOperator::build(
            disc_state.op.grid.clone(),
            disc_state.op.faces.clone(),
            neu_mask,
            0.0,
            OctreeProjectionControl::None,
        )
        .unwrap();
        assert!(
            neu_op.pure_neumann_components().len() >= 2,
            "must detect >= 2 disconnected pure-Neumann fluid chambers"
        );
        let mut neu_state = OctreeFluidState::new(
            disc_state.op.grid.clone(),
            Some(neu_op.mask.clone()),
            OctreeFluidParams::default(),
        )
        .unwrap();
        neu_state.face_vel = deterministic_vec(neu_state.op.faces.faces.len(), 404);
        let neu_rep = neu_state.project(0.05).unwrap();
        assert!(neu_rep.residual_inf <= 1e-12, "pure-Neumann disconnected res {:.3e}", neu_rep.residual_inf);
        assert!(neu_state.max_divergence() <= 1e-11);

        eprintln!(
            "OB3: mgpcg_iters={} (res={:.3e}), cg_iters={} (res={:.3e}), cg_short_res={:.3e}, helm_mg_iters={} vs helm_cg_iters={}, disc_div={disc_div:.3e}",
            mg_stats.iterations,
            mg_stats.residual_inf,
            cg_stats.iterations,
            cg_stats.residual_inf,
            cg_short.residual_inf,
            helm_mg_stats.iterations,
            helm_cg_stats.iterations
        );
    }

    #[test]
    fn ob4_uniform_octree_vs_mac_grid_exact_parity() {
        let dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
        let mut solid = vec![0u8; dims.cell_count()];
        for k in 3..5 {
            for j in 3..5 {
                for i in 3..5 {
                    solid[dims.cell_idx(i, j, k)] = 1;
                }
            }
        }
        let params = FluidParams {
            nu: 0.0,
            kappa: 0.0,
            pressure_solver: PressureSolver::Mgpcg {
                max_iters: 64,
                tol: 1e-13,
                pre_smooth: 2,
                post_smooth: 2,
                coarsest_smooth: 24,
            },
            ..FluidParams::default()
        };
        let solver = OctreeSolverKind::Mgpcg {
            max_iters: 64,
            tol: 1e-13,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
        };
        let dt = 0.05;

        let mut worst_u_diff = 0.0_f64;
        let mut worst_p_diff = 0.0_f64;
        for (label, mask) in [
            ("empty_box", SolidMask::sealed_box(dims)),
            ("solid_obstacle", SolidMask::from_solid_cells(dims, &solid).unwrap()),
        ] {
            let mut mac = FluidGridF64::new(dims, params, mask).unwrap();
            mac.add_thermal_blob(Vec3::new(0.2, 0.1, 0.9), 0.7, 3.0);

            let mut oct = OctreeFluidState::from_uniform_mac(
                &mac,
                BalanceRule::Face,
                solver,
                OctreeProjectionControl::None,
            )
            .unwrap();

            let _ = mac.step(dt).unwrap();
            let _ = oct.step(dt).unwrap();

            let (ou, ov, ow) = oct.to_uniform_mac_velocities().unwrap();
            let du = ou.iter().zip(mac.u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            let dv = ov.iter().zip(mac.v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            let dw = ow.iter().zip(mac.w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            let u_diff = du.max(dv).max(dw);

            let mut p_diff = 0.0_f64;
            for (idx, &leaf) in oct.op.grid.leaves().iter().enumerate() {
                let [i, j, k] = leaf.coords();
                let c = dims.cell_idx(i as usize, j as usize, k as usize);
                p_diff = p_diff.max((oct.p[idx] - mac.p[c]).abs());
            }

            assert!(u_diff <= 1e-11, "{label} uniform velocity parity diff {u_diff:.3e} > 1e-11");
            assert!(p_diff <= 1e-11, "{label} uniform pressure parity diff {p_diff:.3e} > 1e-11");
            worst_u_diff = worst_u_diff.max(u_diff);
            worst_p_diff = worst_p_diff.max(p_diff);
        }

        // Control 1: Skipping projection breaks MacGrid parity >> 1e-6.
        let mut mac_ctrl = FluidGridF64::new(dims, params, SolidMask::sealed_box(dims)).unwrap();
        mac_ctrl.add_thermal_blob(Vec3::new(0.2, 0.1, 0.9), 0.7, 3.0);
        let mut oct_bad = OctreeFluidState::from_uniform_mac(
            &mac_ctrl,
            BalanceRule::Face,
            solver,
            OctreeProjectionControl::SkipProjectionControl,
        )
        .unwrap();
        let _ = mac_ctrl.step(dt).unwrap();
        let _ = oct_bad.step(dt).unwrap();
        let (bu, bv, bw) = oct_bad.to_uniform_mac_velocities().unwrap();
        let bad_u_diff = bu
            .iter()
            .zip(mac_ctrl.u.iter())
            .chain(bv.iter().zip(mac_ctrl.v.iter()))
            .chain(bw.iter().zip(mac_ctrl.w.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(bad_u_diff > 1e-4, "unprojected control must break parity >> 1e-6, got {bad_u_diff:.3e}");

        // Control 2: Coarsening a sub-region breaks 1-to-1 uniform MAC conversion.
        let coarsened =
            oct_bad.op.grid.coarsen_where(&oct_bad.theta, None, |l, d| l.centre(d).x < 0.0).unwrap().grid;
        let coarse_state = OctreeFluidState::new(coarsened, None, oct_bad.params).unwrap();
        assert!(coarse_state.to_uniform_mac_velocities().is_err());

        eprintln!(
            "OB4: uniform_vel_diff={worst_u_diff:.3e}, uniform_p_diff={worst_p_diff:.3e}, bad_ctrl_diff={bad_u_diff:.3e}"
        );
    }

    #[test]
    fn ob5_graded_octree_buoyant_plume_smoke_test() {
        let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        // Refine an interior column in the upper half (`[2.2, 5.8] x [2.2, 5.8] x [4.0, 7.5]`)
        // so the grid has both z-normal and x/y-normal 2:1 T-junctions as the warm plume rises.
        let regions = vec![RefinementRegion {
            min: Vec3::new(2.2, 2.2, 4.0),
            max: Vec3::new(5.8, 5.8, 7.5),
            target_level: 1,
        }];
        let grid = OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap();

        let params = OctreeFluidParams {
            nu: 1e-4,
            kappa: 1e-4,
            hydrostatic_ref: HydrostaticReference::Linear { theta0: 0.0, dtheta_dz: 0.05, z0: 0.0 },
            ..OctreeFluidParams::default()
        };
        let mut state = OctreeFluidState::new(grid.clone(), None, params).unwrap();
        let seed_plume = |st: &mut OctreeFluidState| {
            let plume_centre = Vec3::new(4.0, 4.0, 3.5);
            for (i, &leaf) in st.op.grid.leaves().iter().enumerate() {
                let c = leaf.centre(&dims);
                let d = c - plume_centre;
                let r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                st.theta[i] = 0.05 * c.z + 4.0 * (-r2 / (1.3 * 1.3)).exp();
            }
        };
        seed_plume(&mut state);

        let mass0 = state.scalar_mass();
        let z_centroid = |st: &OctreeFluidState| -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (i, &leaf) in st.op.grid.leaves().iter().enumerate() {
                let c = leaf.centre(&dims);
                let excess = (st.theta[i] - 0.05 * c.z).max(0.0);
                let m = excess * st.op.vol[i];
                num += m * c.z;
                den += m;
            }
            if den > 0.0 { num / den } else { 0.0 }
        };
        let z0 = z_centroid(&state);

        let dt = 0.1;
        let mut max_div = 0.0_f64;
        let mut max_w = 0.0_f64;
        for _ in 0..25 {
            let rep = state.step(dt).unwrap();
            assert!(rep.max_div_after.is_finite() && rep.max_div_after <= 1e-11);
            max_div = max_div.max(rep.max_div_after);
        }
        for (f_idx, face) in state.op.faces.faces.iter().enumerate() {
            if face.axis == FaceAxis::Z {
                max_w = max_w.max(state.face_vel[f_idx]);
            }
        }
        let z1 = z_centroid(&state);
        let mass1 = state.scalar_mass();
        let mass_rel_err = (mass1 - mass0).abs() / mass0.abs().max(1.0);

        let th_lo = state.theta.iter().copied().fold(f64::INFINITY, f64::min);
        let th_hi = state.theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            state.theta.iter().all(|v| v.is_finite())
                && state.face_vel.iter().all(|v| v.is_finite())
                && th_lo >= -1e-12
                && th_hi <= 4.5,
            "plume theta out of smooth bounds: [{th_lo:.3e}, {th_hi:.3e}]"
        );
        assert!(mass_rel_err <= 1e-12, "plume mass conservation err {mass_rel_err:.3e} > 1e-12");
        assert!(
            max_w > 1e-3 && z1 > z0,
            "plume must rise buoyantly: max_w={max_w:.3e}, z0={z0:.4} -> z1={z1:.4}"
        );

        // Failing control 1: SkipProjectionControl leaves large divergence >> 1e-4.
        let mut skip_state = OctreeFluidState::new(
            grid.clone(),
            None,
            OctreeFluidParams { control: OctreeProjectionControl::SkipProjectionControl, ..params },
        )
        .unwrap();
        seed_plume(&mut skip_state);
        let skip_rep = skip_state.step(dt).unwrap();
        assert!(
            skip_rep.max_div_after > 1e-4,
            "SkipProjectionControl must leave divergence >> 1e-4, got {:.3e}",
            skip_rep.max_div_after
        );

        // Failing control 2: NonWellBalancedBuoyancyControl on ambient stratification generates
        // spurious T-junction currents >> 1e-6 even with zero plume.
        let mut nonwb_state = OctreeFluidState::new(
            grid,
            None,
            OctreeFluidParams { control: OctreeProjectionControl::NonWellBalancedBuoyancyControl, ..params },
        )
        .unwrap();
        for (i, &leaf) in nonwb_state.op.grid.leaves().iter().enumerate() {
            nonwb_state.theta[i] = 0.5 * leaf.centre(&dims).z;
        }
        let _ = nonwb_state.step(dt).unwrap();
        assert!(nonwb_state.max_speed() > 1e-5, "bad max_speed={:.3e}", nonwb_state.max_speed());

        eprintln!(
            "OB5: max_div={max_div:.3e}, mass_err={mass_rel_err:.3e}, max_w={max_w:.4}, z={z0:.4}->{z1:.4}, skip_div={:.3e}, nonwb_u={:.3e}",
            skip_rep.max_div_after,
            nonwb_state.max_speed()
        );
    }

    cav_validate::case! {
        test: validation_octree_well_balanced_buoyancy_and_mgpcg_projection,
        name: "fluid.octree_well_balanced_buoyancy_and_mgpcg_projection",
        subsystem: "fluid",
        slice: "S9",
        reference: ClosedForm,
        against: "Well-balanced hydrostatic rest (<= 1e-12), SPD octree projection (div <= 1e-11), and uniform MacGrid parity (<= 1e-11)",
        unit: Relative,
        tolerance: 1e-11,
        measure: {
            let grid = build_graded_grid(4);
            let params = OctreeFluidParams { kappa: 0.0, ..OctreeFluidParams::default() };
            let mut rest = OctreeFluidState::new(grid.clone(), None, params).unwrap();
            for (i, &leaf) in rest.op.grid.leaves().iter().enumerate() {
                rest.theta[i] = 0.8 + 0.4 * leaf.centre(&grid.dims).z;
            }
            for _ in 0..5 {
                let _ = rest.step(0.05).unwrap();
            }
            let rest_u = rest.max_speed();
            let rest_div = rest.max_divergence();

            // Uniform MacGrid parity check.
            let udims = FluidDims::new(8, 8, 8, 0.25, Vec3::ZERO).unwrap();
            let uparams = FluidParams { nu: 0.0, kappa: 0.0, ..FluidParams::default() };
            let mut mac = FluidGridF64::new(udims, uparams, SolidMask::sealed_box(udims)).unwrap();
            mac.add_thermal_blob(Vec3::new(1.0, 1.0, 1.0), 0.5, 2.0);
            let mut oct_u = OctreeFluidState::from_uniform_mac(
                &mac,
                BalanceRule::Face,
                OctreeSolverKind::default(),
                OctreeProjectionControl::None,
            )
            .unwrap();
            let _ = mac.step(0.05).unwrap();
            let _ = oct_u.step(0.05).unwrap();
            let (ou, ov, ow) = oct_u.to_uniform_mac_velocities().unwrap();
            let parity_u = ou
                .iter()
                .zip(mac.u.iter())
                .chain(ov.iter().zip(mac.v.iter()))
                .chain(ow.iter().zip(mac.w.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let mut parity_p = 0.0_f64;
            for (idx, &leaf) in oct_u.op.grid.leaves().iter().enumerate() {
                let [i, j, k] = leaf.coords();
                parity_p = parity_p.max((oct_u.p[idx] - mac.p[udims.cell_idx(i as usize, j as usize, k as usize)]).abs());
            }

            // Paired failing control must fail hydrostatic rest.
            let mut bad = OctreeFluidState::new(
                grid,
                None,
                OctreeFluidParams {
                    control: OctreeProjectionControl::NonWellBalancedBuoyancyControl,
                    ..params
                },
            )
            .unwrap();
            bad.theta = rest.theta.clone();
            let _ = bad.step(0.05).unwrap();
            assert!(bad.max_speed() > 1e-5);

            cav_validate::Measured::Error(rest_u.max(rest_div).max(parity_u).max(parity_p))
        },
    }
}
