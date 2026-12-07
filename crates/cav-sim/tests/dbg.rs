use cav_core::Vec3;
use cav_sim::dynamics::{Params, RigidBody, Tier, World};
#[test]
fn dbg() {
    let g = 9.80665;
    let mu = 0.2;
    let mut world = World::new(Params::from_tier(Tier::Standard, [0.0, 0.0, -g]));
    world.add(RigidBody::floor(0.0).with_surface(mu, 0.0));
    let id = world.add(RigidBody::cuboid(1.0, [0.1; 3], Vec3::new(0.0, 0.0, 0.1)).with_surface(mu, 0.0));
    world.run_until(1.0);
    let t0 = world.time();
    world.bodies[id].v.x = 2.0;
    let x0 = world.bodies[id].x.x;
    for k in 0..400 {
        world.step_frame();
        let b = &world.bodies[id];
        let t = world.time() - t0;
        if k < 6 || k % 40 == 0 {
            eprintln!(
                "t {:.4} dv {:.3e} dx {:.3e} z {:.7} w {:.2e}",
                t,
                b.v.x - (2.0 - mu * g * t),
                (b.x.x - x0) - (2.0 * t - 0.5 * mu * g * t * t),
                b.x.z,
                b.w.length()
            );
        }
    }
}
