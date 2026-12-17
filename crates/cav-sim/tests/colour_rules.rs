//! Voxel colour as material data (TASK-S21-05, `docs/research/voxel-lighting.md` §7): the rule a
//! material may carry, its checks, its file forms and what the compiled world holds. The shader's
//! arithmetic is `cav-render`'s (`voxel_colour.rs`) and its pixels the GPU tier's
//! (`cav-render/tests/gpu_voxel_colour.rs`). Criteria, written before any run:
//!
//! 1. **A bad rule is refused with its path.** A jitter that is NaN, negative or above 1, a height
//!    range that is not rising or not finite, a blend to nothing, to itself or to a label the list
//!    does not hold, and a blend with neither a height range nor a face set are each refused,
//!    naming `materials[n].colour_rule…`. *Control:* the rule with each fault mended is accepted.
//! 2. **The file forms are the old forms.** A material without a rule writes no `colour_rule` key
//!    (so every file written before it reads and writes the same), a rule round-trips, a typo in
//!    its keys is refused.
//! 3. **A saved world keeps its rule and one without keeps its bytes.** Round trip of a rule with
//!    a blend (heights, faces) and one with a jitter only; a world without a rule saves the bytes it
//!    did; a file with unknown flags is refused. *Control:* the two worlds' bytes differ.
//! 4. **The compiled world holds the table beside the colours.** Empty without a rule; two rows
//!    a material with; the colours are the same either way (the data look's input is untouched).

use cav_sim::materials::{self, BlendFaces, BlendSpec, ColourRuleSpec, MaterialSpec};
use cav_sim::world::{
    BaseSpec, LodSpec, RecipeSpec, SavedWorld, StreamSpec, World, WorldReadSpec, WorldSpec,
};

fn grass(rule: ColourRuleSpec) -> MaterialSpec {
    MaterialSpec { colour_rule: Some(rule), ..MaterialSpec::plain("grass", 1500.0, "#4a7a3a") }
}

fn rock() -> MaterialSpec {
    MaterialSpec::plain("rock", 2700.0, "#808080")
}

fn blend(to: &str, height: Option<[f64; 2]>, faces: BlendFaces) -> Option<BlendSpec> {
    Some(BlendSpec { to: to.into(), height, faces })
}

fn good() -> ColourRuleSpec {
    ColourRuleSpec { jitter: 0.2, blend: blend("rock", Some([5.0, 9.0]), BlendFaces::Steep) }
}

fn refused(rule: ColourRuleSpec) -> String {
    materials::validate(&[grass(rule), rock()]).unwrap_err().0
}

#[test]
fn a_bad_rule_is_refused_with_its_path_and_the_mended_rule_is_not() {
    assert_eq!(materials::validate(&[grass(good()), rock()]), Ok(()), "control: the good rule is accepted");
    for jitter in [f64::NAN, -0.1, 1.5, f64::INFINITY] {
        let why = refused(ColourRuleSpec { jitter, ..good() });
        assert!(why.starts_with("materials[0].colour_rule.jitter"), "{jitter}: {why}");
    }
    // Finite and rising in f64 but not in the f32 the GPU gets: each gave a NaN colour (PR 436 review).
    for height in [
        [9.0, 5.0],
        [5.0, 5.0],
        [f64::NAN, 9.0],
        [5.0, f64::INFINITY],
        [-1e300, 1e300],
        [1.0, 1.000_000_000_001],
        [0.0, 1e300],
        [1e38, 1e39],
        [0.0, 2e7],
    ] {
        let why = refused(ColourRuleSpec { blend: blend("rock", Some(height), BlendFaces::All), ..good() });
        assert!(why.starts_with("materials[0].colour_rule.blend.height"), "{height:?}: {why}");
    }
    for to in ["", "grass", "granite"] {
        let why = refused(ColourRuleSpec { blend: blend(to, Some([5.0, 9.0]), BlendFaces::All), ..good() });
        assert!(why.contains("colour_rule.blend.to"), "`{to}`: {why}");
    }
    let constant = refused(ColourRuleSpec { blend: blend("rock", None, BlendFaces::All), ..good() });
    assert!(constant.starts_with("materials[0].colour_rule.blend"), "{constant}");
    // Control: the widest range allowed and a one-millimetre step are accepted.
    for height in [[-1.0e7, 1.0e7], [0.0, 0.001]] {
        let ok = ColourRuleSpec { blend: blend("rock", Some(height), BlendFaces::All), ..good() };
        assert_eq!(materials::validate(&[grass(ok), rock()]), Ok(()), "{height:?}");
    }
    // A world's own list is checked the same way (its path says `world.materials`).
    let mut world = one_material_world();
    world.materials[0].colour_rule =
        Some(ColourRuleSpec { blend: blend("granite", Some([5.0, 9.0]), BlendFaces::All), ..good() });
    let why = world.validate().unwrap_err().0;
    assert!(why.starts_with("world.materials[0].colour_rule.blend.to"), "{why}");
    // A face set alone (rock on every steep face at any height) is a rule.
    let faces_only = ColourRuleSpec { blend: blend("rock", None, BlendFaces::Steep), ..good() };
    assert_eq!(materials::validate(&[grass(faces_only), rock()]), Ok(()));
}

#[test]
fn the_file_forms_are_the_old_forms() {
    let plain = serde_json::to_value(rock()).unwrap();
    assert!(plain.get("colour_rule").is_none(), "a material without a rule writes no key: {plain}");
    let with = serde_json::to_string(&grass(good())).unwrap();
    let back: MaterialSpec = serde_json::from_str(&with).unwrap();
    assert_eq!(back, grass(good()));
    // A jitter of 0 is not written; a rule of nothing but a blend reads without one.
    let only_blend = ColourRuleSpec { jitter: 0.0, ..good() };
    let text = serde_json::to_string(&only_blend).unwrap();
    assert!(!text.contains("jitter"), "{text}");
    assert_eq!(serde_json::from_str::<ColourRuleSpec>(&text).unwrap(), only_blend);
    // Control: a typo in a key is refused, not read as the default rule.
    assert!(serde_json::from_str::<ColourRuleSpec>(r#"{"jiter":0.2}"#).is_err());
    assert!(serde_json::from_str::<ColourRuleSpec>(r#"{"blend":{"to":"rock","hight":[1,2]}}"#).is_err());
}

fn one_material_world() -> WorldSpec {
    WorldSpec {
        pitch: 0.25,
        supersample: 2,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![grass(good()), rock()],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(RecipeSpec { version: 1, seed: 1, layers: Vec::new() }),
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    }
}

#[test]
fn a_saved_world_keeps_its_rule_and_a_world_without_keeps_its_bytes() {
    let spec = one_material_world();
    let with = SavedWorld::new(spec.clone()).unwrap().to_bytes().unwrap();
    let back = SavedWorld::from_bytes(&with).unwrap();
    assert_eq!(back.spec().materials[0].colour_rule, Some(good()));
    // A jitter-only rule and a blend with faces only (no heights) come back as they went.
    for rule in [
        ColourRuleSpec { jitter: 0.35, blend: None },
        ColourRuleSpec { jitter: 0.0, blend: blend("rock", None, BlendFaces::Flat) },
    ] {
        let mut s = spec.clone();
        s.materials[0].colour_rule = Some(rule.clone());
        let bytes = SavedWorld::new(s).unwrap().to_bytes().unwrap();
        assert_eq!(SavedWorld::from_bytes(&bytes).unwrap().spec().materials[0].colour_rule, Some(rule));
    }
    let mut bare = spec.clone();
    bare.materials[0].colour_rule = None;
    let without = SavedWorld::new(bare).unwrap().to_bytes().unwrap();
    assert_ne!(with, without, "control: the rule is saved");
    assert!(SavedWorld::from_bytes(&without).unwrap().spec().materials[0].colour_rule.is_none());
    // The flags byte follows the jitter (8 bytes): unknown bits are refused, not misread.
    let at = with.windows(8).position(|w| w == 0.2f64.to_bits().to_le_bytes()).unwrap() + 8;
    let mut bad = with.clone();
    bad[at] |= 0xF0;
    assert!(SavedWorld::from_bytes(&bad).is_err());
}

#[test]
fn the_compiled_world_holds_the_table_beside_the_colours() {
    let mut spec = one_material_world();
    let ruled = World::new(&spec);
    spec.materials[0].colour_rule = None;
    let plain = World::new(&spec);
    assert!(plain.colour_rules.is_empty(), "no rule, no table to carry or upload");
    assert_eq!(ruled.colours, plain.colours, "the data look's input is the same either way");
    assert_eq!(ruled.colour_rules.len(), 4, "two rows a material");
    assert_eq!(ruled.colour_rules[0], [0.2, 2.0, 5.0, 9.0], "jitter, the target's index + 1, the heights");
    assert_eq!(ruled.colour_rules[1][0], 1.0 + 2.0, "a height range and the steep faces");
    assert_eq!(ruled.colour_rules[2..], [[0.0; 4]; 2], "rock has no rule");
}
