//! `cav-app`: the Cavendish window, or (with `--screenshot`) the same application drawn to a PNG
//! with no window at all. The work is `cav_app::window` (natively; a page has no window).

// The counting allocator (`prof-alloc`), the viewer's memory view (`tracy`), both, or neither.
#[cfg(feature = "prof-alloc")]
#[global_allocator]
static ALLOCATOR: cav_prof::live::Allocator<cav_prof_alloc::Counting> =
    cav_prof::live::allocator(cav_prof_alloc::Counting);
#[cfg(all(feature = "tracy", not(feature = "prof-alloc")))]
#[global_allocator]
static ALLOCATOR: cav_prof::live::Allocator<std::alloc::System> =
    cav_prof::live::allocator(std::alloc::System);

fn main() -> std::process::ExitCode {
    cav_prof::live::init_from_env();
    cav_app::window::main()
}
