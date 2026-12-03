use cav_infer::report::*;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let draws: usize = args[1].parse().unwrap();
    for preset in [Preset::Aion10, Preset::Aice] {
        for y0 in [8.0, 15.0] {
            let mut s = Study::walker(preset, y0);
            s.draws = draws; s.threads = 4; s.compare_truth_start = true;
            let row = s.run().unwrap();
            println!("{} y0={} snr={:.0} logr={:.4} templates={} secs={:?}", preset.name(), y0, row.snr, row.log_r, row.templates, row.seconds);
            println!("  crb {:?}", row.crb);
            println!("  ratio {:.2?} half {:.2?} bias {:.2?} cov {:.2} conv {}/{} box {} misses {:?} reads/draw {:.0}", row.ratio(), row.ratio_half_sigma(), row.bias_ratio(), row.coverage, row.converged, row.draws, row.on_the_box, row.bank_misses, row.reads_per_draw);
        }
    }
}
