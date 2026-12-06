use super::*;
use cav_core::recipe::ALL_STRUCTURES;

#[test]
fn explore() {
    for kind in ALL_STRUCTURES {
        let f = Fixture::build(kind);
        println!("== {} grid {:?} solid {} feature {} digest {:016x}", kind.name(), f.grid.n, f.grid.count(), f.feature_count(), f.grid.digest());
        for rule in RULES {
            for s in FACTORS {
                let l = f.level(rule, s);
                println!("  {:?} cell {:.1}: E {:.2} own {:.2} air {:?} recall {:.2} vol {:.2} applies {} -> {:?}", rule, l.cell, l.e, l.own_e, l.air_kept.map(|a| (a*100.0).round()), l.recall, l.volume_ratio, l.applies, f.lt11(&l, l.own_e));
            }
        }
    }
}

#[test]
fn sweep() {
    for kind in [Structure::Bridge, Structure::Arch, Structure::Overhang] {
        for lift in 0..16 {
            let f = Fixture::build_lifted(kind, lift);
            let mut row = String::new();
            for s in [2, 4, 8] {
                if f.applies(s) {
                    let l = f.level(Rule::Fraction, s);
                    row += &format!(" cell {:.1}: air {:.0} recall {:.2} own {:.2};", l.cell, l.air_kept.unwrap() * 100.0, l.recall, l.own_e);
                }
            }
            println!("{} lift {lift}:{row}", kind.name());
        }
    }
}
