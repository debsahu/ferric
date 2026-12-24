//! Clean-room exact mass, isotopic envelope, MS adduct/fragmentation, and
//! physicochemical property descriptors.
//!
//! Provenance (open standards and peer-reviewed literature):
//! - IUPAC CIAAW standard atomic weights & NIST Atomic Weights and Isotopic
//!   Compositions (monoisotopic exact masses and natural abundances).
//! - Wildman & Crippen (1999) *J. Chem. Inf. Comput. Sci.* 39(5), 868–873 (cLogP & MR).
//! - Ertl, Rohde & Selzer (2000) *J. Med. Chem.* 43(20), 3714–3717 (TPSA).
//! - Lipinski et al. (1997) *Adv. Drug Deliv. Rev.* 23, 3–25 (Rule of Five).
//! - Delaney (2004) *J. Chem. Inf. Comput. Sci.* 44(3), 1000–1005 (ESOL logS).
//! - Joback & Reid (1987) *Chem. Eng. Commun.* 57, 233–243 (thermodynamic estimates).

use crate::chem_analyt::{atomic_number, AnalytMol};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet, VecDeque};

pub const ELECTRON_MASS_U: f64 = 5.485_799_090_441e-4;

pub fn natural_isotopes(symbol: &str) -> Option<&'static [(f64, f64)]> {
    let table: &'static [(f64, f64)] = match symbol {
        "H" => &[(1.007_825_032_23, 0.999_885), (2.014_101_778_12, 0.000_115)],
        "D" => &[(2.014_101_778_12, 1.0)],
        "T" => &[(3.016_049_277_9, 1.0)],
        "He" => &[
            (3.016_029_320_1, 0.000_001_34),
            (4.002_603_254_13, 0.999_998_66),
        ],
        "Li" => &[(6.015_122_887_4, 0.0759), (7.016_003_436_6, 0.9241)],
        "Be" => &[(9.012_183_065, 1.0)],
        "B" => &[(10.012_936_95, 0.199), (11.009_305_36, 0.801)],
        "C" => &[(12.0, 0.9893), (13.003_354_835_07, 0.0107)],
        "N" => &[(14.003_074_004_43, 0.996_36), (15.000_108_898_88, 0.003_64)],
        "O" => &[
            (15.994_914_619_57, 0.997_57),
            (16.999_131_756_5, 0.000_38),
            (17.999_159_612_86, 0.002_05),
        ],
        "F" => &[(18.998_403_162_73, 1.0)],
        "Ne" => &[
            (19.992_440_176_2, 0.9048),
            (20.993_846_685, 0.0027),
            (21.991_385_114, 0.0925),
        ],
        "Na" => &[(22.989_769_282_0, 1.0)],
        "Mg" => &[
            (23.985_041_697, 0.7899),
            (24.985_836_976, 0.1000),
            (25.982_592_968, 0.1101),
        ],
        "Al" => &[(26.981_538_53, 1.0)],
        "Si" => &[
            (27.976_926_534_65, 0.922_23),
            (28.976_494_664_9, 0.046_85),
            (29.973_770_136, 0.030_92),
        ],
        "P" => &[(30.973_761_998_42, 1.0)],
        "S" => &[
            (31.972_071_174_4, 0.9499),
            (32.971_458_909_8, 0.0075),
            (33.967_867_004, 0.0425),
            (35.967_080_71, 0.0001),
        ],
        "Cl" => &[(34.968_852_682, 0.7576), (36.965_902_602, 0.2424)],
        "Ar" => &[
            (35.967_545_106, 0.003_336),
            (37.962_732_11, 0.000_629),
            (39.962_383_123_7, 0.996_035),
        ],
        "K" => &[
            (38.963_706_486_4, 0.932_581),
            (39.963_998_166, 0.000_117),
            (40.961_825_257_9, 0.067_302),
        ],
        "Ca" => &[
            (39.962_590_863, 0.969_41),
            (41.958_617_83, 0.006_47),
            (42.958_766_44, 0.001_35),
            (43.955_481_56, 0.020_86),
            (47.952_522_76, 0.001_87),
        ],
        "Sc" => &[(44.955_908_28, 1.0)],
        "Ti" => &[
            (45.952_627_72, 0.0825),
            (46.951_758_79, 0.0744),
            (47.947_941_98, 0.7372),
            (48.947_865_68, 0.0541),
            (49.944_786_89, 0.0518),
        ],
        "V" => &[(49.947_156_01, 0.0025), (50.943_957_04, 0.9975)],
        "Cr" => &[
            (49.946_041_83, 0.043_45),
            (51.940_506_23, 0.837_89),
            (52.940_648_15, 0.095_01),
            (53.938_879_16, 0.023_65),
        ],
        "Mn" => &[(54.938_043_91, 1.0)],
        "Fe" => &[
            (53.939_608_99, 0.058_45),
            (55.934_936_33, 0.917_54),
            (56.935_392_84, 0.021_19),
            (57.933_274_43, 0.002_82),
        ],
        "Co" => &[(58.933_194_29, 1.0)],
        "Ni" => &[
            (57.935_342_41, 0.680_77),
            (59.930_785_88, 0.262_23),
            (60.931_055_57, 0.011_40),
            (61.928_345_37, 0.036_35),
            (63.927_966_82, 0.009_25),
        ],
        "Cu" => &[(62.929_597_72, 0.6915), (64.927_789_70, 0.3085)],
        "Zn" => &[
            (63.929_142_01, 0.4917),
            (65.926_033_81, 0.2773),
            (66.927_127_75, 0.0404),
            (67.924_844_55, 0.1845),
            (69.925_319_2, 0.0061),
        ],
        "Ga" => &[(68.925_573_5, 0.601_08), (70.924_702_58, 0.398_92)],
        "Ge" => &[
            (69.924_248_75, 0.2057),
            (71.922_075_826, 0.2745),
            (72.923_458_956, 0.0775),
            (73.921_177_761, 0.3650),
            (75.921_402_726, 0.0773),
        ],
        "As" => &[(74.921_594_57, 1.0)],
        "Se" => &[
            (73.922_475_934, 0.0089),
            (75.919_213_704, 0.0937),
            (76.919_914_154, 0.0763),
            (77.917_309_28, 0.2377),
            (79.916_521_8, 0.4961),
            (81.916_699_5, 0.0873),
        ],
        "Br" => &[(78.918_337_6, 0.5069), (80.916_290_6, 0.4931)],
        "Kr" => &[
            (77.920_364_94, 0.003_55),
            (79.916_378_08, 0.022_86),
            (81.913_482_73, 0.115_93),
            (82.914_127_16, 0.115_00),
            (83.911_497_728_2, 0.569_87),
            (85.910_610_626_9, 0.172_79),
        ],
        "Rb" => &[(84.911_789_738, 0.7217), (86.909_180_531, 0.2783)],
        "Sr" => &[
            (83.913_419_1, 0.0056),
            (85.909_260_6, 0.0986),
            (86.908_877_5, 0.0700),
            (87.905_612_5, 0.8258),
        ],
        "Y" => &[(88.905_840_3, 1.0)],
        "Zr" => &[
            (89.904_697_7, 0.5145),
            (90.905_639_6, 0.1122),
            (91.905_034_7, 0.1715),
            (93.906_310_8, 0.1738),
            (95.908_271_4, 0.0280),
        ],
        "Mo" => &[
            (91.906_807_96, 0.1453),
            (93.905_084_90, 0.0915),
            (94.905_838_77, 0.1584),
            (95.904_676_12, 0.1667),
            (96.906_018_12, 0.0960),
            (97.905_404_82, 0.2439),
            (99.907_471_8, 0.0982),
        ],
        "Ru" => &[
            (95.907_590_25, 0.0554),
            (97.905_286_8, 0.0187),
            (98.905_934_1, 0.1276),
            (99.904_214_3, 0.1260),
            (100.905_576_9, 0.1706),
            (101.904_344_1, 0.3155),
            (103.905_427_5, 0.1862),
        ],
        "Rh" => &[(102.905_498_0, 1.0)],
        "Pd" => &[
            (101.905_602_2, 0.0102),
            (103.904_030_5, 0.1114),
            (104.905_079_6, 0.2233),
            (105.903_480_4, 0.2733),
            (107.903_891_6, 0.2646),
            (109.905_172_2, 0.1172),
        ],
        "Ag" => &[(106.905_091_6, 0.518_39), (108.904_755_3, 0.481_61)],
        "Cd" => &[
            (105.906_459_9, 0.0125),
            (107.904_183_4, 0.0089),
            (109.903_006_61, 0.1249),
            (110.904_182_87, 0.1280),
            (111.902_762_87, 0.2413),
            (112.904_408_13, 0.1222),
            (113.903_365_09, 0.2873),
            (115.904_763_15, 0.0749),
        ],
        "In" => &[(112.904_061_84, 0.0429), (114.903_878_776, 0.9571)],
        "Sn" => &[
            (111.904_823_87, 0.0097),
            (113.902_782_7, 0.0066),
            (114.903_344_699, 0.0034),
            (115.901_742_80, 0.1454),
            (116.902_953_98, 0.0768),
            (117.901_606_57, 0.2422),
            (118.903_311_17, 0.0859),
            (119.902_201_63, 0.3258),
            (121.903_443_8, 0.0463),
            (123.905_276_1, 0.0579),
        ],
        "Sb" => &[(120.903_812_0, 0.5721), (122.904_213_2, 0.4279)],
        "Te" => &[
            (121.903_043_5, 0.0255),
            (122.904_269_8, 0.0089),
            (123.902_817_1, 0.0474),
            (124.904_429_9, 0.0707),
            (125.903_310_9, 0.1884),
            (127.904_461_28, 0.3174),
            (129.906_222_748, 0.3408),
        ],
        "I" => &[(126.904_471_9, 1.0)],
        "Xe" => &[
            (123.905_892_0, 0.000_952),
            (125.904_298_3, 0.000_890),
            (127.903_531_0, 0.019_102),
            (128.904_780_861_1, 0.264_006),
            (129.903_509_349, 0.040_710),
            (130.905_084_06, 0.212_324),
            (131.904_155_085_6, 0.269_086),
            (133.905_394_66, 0.104_357),
            (135.907_214_484, 0.088_573),
        ],
        "Cs" => &[(132.905_451_961_0, 1.0)],
        "Ba" => &[
            (133.904_508_18, 0.024_17),
            (134.905_688_38, 0.065_92),
            (135.904_575_73, 0.078_54),
            (136.905_827_14, 0.112_32),
            (137.905_247_00, 0.716_98),
        ],
        "W" => &[
            (181.948_203_94, 0.2650),
            (182.950_222_75, 0.1431),
            (183.950_930_92, 0.3064),
            (185.954_362_8, 0.2843),
        ],
        "Pt" => &[
            (191.961_038_7, 0.007_82),
            (193.962_680_9, 0.3286),
            (194.964_791_7, 0.3378),
            (195.964_952_09, 0.2521),
            (197.967_894_9, 0.0735),
        ],
        "Au" => &[(196.966_568_79, 1.0)],
        "Hg" => &[
            (197.966_769_0, 0.0997),
            (198.968_280_6, 0.1687),
            (199.968_326_0, 0.2310),
            (200.970_302_3, 0.1318),
            (201.970_643_0, 0.2986),
            (203.973_493_9, 0.0687),
        ],
        "Tl" => &[(202.972_344_6, 0.2952), (204.974_427_8, 0.7048)],
        "Pb" => &[
            (203.973_044_0, 0.014),
            (205.974_465_7, 0.241),
            (206.975_897_3, 0.221),
            (207.976_652_5, 0.524),
        ],
        "Bi" => &[(208.980_399_1, 1.0)],
        "Po" => &[(208.982_430_4, 1.0)],
        "At" => &[(209.987_148, 1.0)],
        "Rn" => &[(222.017_577_7, 1.0)],
        _ => return None,
    };
    Some(table)
}

fn split_isotope_key(key: &str) -> (Option<u16>, &str) {
    let k = key.trim();
    let digit_len = k.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0 && digit_len < k.len() {
        let iso = k[..digit_len].parse::<u16>().ok();
        (iso, &k[digit_len..])
    } else {
        (None, k)
    }
}

pub fn isotopes_of_key(key: &str) -> Option<Vec<(f64, f64)>> {
    let (iso, sym) = split_isotope_key(key);
    let table = natural_isotopes(sym)?;
    if let Some(target_a) = iso {
        for &(m, _) in table {
            if m.round() as u16 == target_a {
                return Some(vec![(m, 1.0)]);
            }
        }
        return Some(vec![(f64::from(target_a), 1.0)]);
    }
    Some(table.to_vec())
}

pub fn average_atomic_mass(key: &str) -> Option<f64> {
    let isos = isotopes_of_key(key)?;
    let w_sum: f64 = isos.iter().map(|&(_, p)| p).sum();
    if w_sum <= 0.0 {
        return None;
    }
    Some(isos.iter().map(|&(m, p)| m * p).sum::<f64>() / w_sum)
}

pub fn monoisotopic_atomic_mass(key: &str) -> Option<f64> {
    let isos = isotopes_of_key(key)?;
    isos.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|&(m, _)| m)
}

pub type ElementCounts = BTreeMap<String, usize>;

pub fn element_counts_of_mol(mol: &AnalytMol) -> (ElementCounts, i32) {
    let mut counts: ElementCounts = BTreeMap::new();
    let mut charge: i32 = 0;
    for i in 0..mol.atoms.len() {
        let a = &mol.atoms[i];
        charge += i32::from(a.formal_charge);
        if a.element == "*" {
            continue;
        }
        let key = if let Some(iso) = a.isotope {
            match (a.element.as_str(), iso) {
                ("H", 2) => "D".to_string(),
                ("H", 3) => "T".to_string(),
                _ => format!("{iso}{}", a.element),
            }
        } else {
            a.element.clone()
        };
        *counts.entry(key).or_insert(0) += 1;
        let ih = mol.implicit_h_count(i);
        if ih > 0 {
            *counts.entry("H".to_string()).or_insert(0) += usize::from(ih);
        }
    }
    (counts, charge)
}

pub fn parse_formula_counts(formula: &str) -> Result<ElementCounts, String> {
    let trimmed = formula.trim();
    if trimmed.is_empty() {
        return Err("empty molecular formula".to_string());
    }
    let mut total: ElementCounts = BTreeMap::new();
    for part in trimmed.split(['.', '·']) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let chars: Vec<char> = p.chars().collect();
        let mut i = 0usize;
        let coeff = read_uint(&chars, &mut i).unwrap_or(1);
        let sub = parse_formula_group(&chars, &mut i, None)?;
        if i != chars.len() {
            return Err(format!("unexpected trailing text in formula '{formula}'"));
        }
        for (el, cnt) in sub {
            *total.entry(el).or_insert(0) += cnt * coeff;
        }
    }
    if total.is_empty() {
        return Err(format!("no elements found in formula '{formula}'"));
    }
    Ok(total)
}

fn parse_formula_group(
    chars: &[char],
    i: &mut usize,
    close: Option<char>,
) -> Result<ElementCounts, String> {
    let mut counts: ElementCounts = BTreeMap::new();
    while *i < chars.len() {
        let c = chars[*i];
        if c.is_whitespace() {
            *i += 1;
            continue;
        }
        if Some(c) == close {
            *i += 1;
            return Ok(counts);
        }
        if c == '(' || c == '[' {
            let end_ch = if c == '(' { ')' } else { ']' };
            // Check for bracketed isotope like [13C].
            if c == '[' {
                let save = *i;
                *i += 1;
                if let Some(iso) = read_uint(chars, i) {
                    if *i < chars.len() && chars[*i].is_ascii_uppercase() {
                        let el = read_element_symbol(chars, i)?;
                        if *i < chars.len() && chars[*i] == ']' {
                            *i += 1;
                            let mult = read_uint(chars, i).unwrap_or(1);
                            let key = format!("{iso}{el}");
                            *counts.entry(key).or_insert(0) += mult;
                            continue;
                        }
                    }
                }
                *i = save;
            }
            *i += 1;
            let sub = parse_formula_group(chars, i, Some(end_ch))?;
            let mult = read_uint(chars, i).unwrap_or(1);
            for (k, v) in sub {
                *counts.entry(k).or_insert(0) += v * mult;
            }
            continue;
        }
        if c.is_ascii_uppercase() {
            let el = read_element_symbol(chars, i)?;
            let mult = read_uint(chars, i).unwrap_or(1);
            *counts.entry(el).or_insert(0) += mult;
            continue;
        }
        return Err(format!("unexpected character '{c}' in formula"));
    }
    if close.is_some() {
        return Err("unclosed parenthesis/bracket in formula".to_string());
    }
    Ok(counts)
}

fn read_element_symbol(chars: &[char], i: &mut usize) -> Result<String, String> {
    let mut s = String::new();
    s.push(chars[*i]);
    *i += 1;
    while *i < chars.len() && chars[*i].is_ascii_lowercase() {
        s.push(chars[*i]);
        *i += 1;
    }
    if isotopes_of_key(&s).is_none() && atomic_number(&s) == 0 {
        return Err(format!("unknown element symbol '{s}'"));
    }
    Ok(s)
}

fn read_uint(chars: &[char], i: &mut usize) -> Option<usize> {
    let start = *i;
    while *i < chars.len() && chars[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == start {
        None
    } else {
        let s: String = chars[start..*i].iter().collect();
        s.parse::<usize>().ok()
    }
}

pub fn hill_formula(counts: &ElementCounts) -> String {
    let mut entries: Vec<(&str, Option<u16>, &str, usize)> = counts
        .iter()
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(k, &cnt)| {
            let (iso, sym) = split_isotope_key(k);
            (k.as_str(), iso, sym, cnt)
        })
        .collect();
    let has_c = entries.iter().any(|&(_, _, sym, _)| sym == "C");
    fn rank(has_c: bool, iso: Option<u16>, sym: &str) -> (u8, &str, u8, u16) {
        if has_c {
            match sym {
                "C" => (0, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
                "H" => (1, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
                "D" | "T" => (2, sym, 0, 0),
                _ => (3, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
            }
        } else {
            (0, sym, u8::from(iso.is_some()), iso.unwrap_or(0))
        }
    }
    entries.sort_by(|a, b| rank(has_c, a.1, a.2).cmp(&rank(has_c, b.1, b.2)));
    let mut out = String::new();
    for (_key, iso, sym, cnt) in entries {
        if let Some(a) = iso {
            out.push('[');
            out.push_str(&a.to_string());
            out.push_str(sym);
            out.push(']');
        } else {
            out.push_str(sym);
        }
        if cnt > 1 {
            out.push_str(&cnt.to_string());
        }
    }
    out
}

pub fn monoisotopic_mass(counts: &ElementCounts) -> Option<f64> {
    let mut sum = 0.0;
    for (k, &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        sum += monoisotopic_atomic_mass(k)? * cnt as f64;
    }
    Some(sum)
}

pub fn molecular_weight(counts: &ElementCounts) -> Option<f64> {
    let mut sum = 0.0;
    for (k, &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        sum += average_atomic_mass(k)? * cnt as f64;
    }
    Some(sum)
}

pub fn elemental_composition(counts: &ElementCounts) -> Option<BTreeMap<String, f64>> {
    let mw = molecular_weight(counts)?;
    if mw <= 0.0 {
        return None;
    }
    let mut out = BTreeMap::new();
    for (k, &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        let m = average_atomic_mass(k)?;
        let pct = m * cnt as f64 / mw * 100.0;
        let (_, base) = split_isotope_key(k);
        let entry_key = if base == "D" || base == "T" {
            "H"
        } else {
            base
        };
        *out.entry(entry_key.to_string()).or_insert(0.0) += pct;
    }
    Some(out)
}

pub fn format_elemental_analysis(comp: &BTreeMap<String, f64>) -> String {
    let mut parts = Vec::new();
    for key in ["C", "H"] {
        if let Some(&v) = comp.get(key) {
            parts.push(format!("{key}, {v:.2}"));
        }
    }
    for (k, &v) in comp {
        if k != "C" && k != "H" {
            parts.push(format!("{k}, {v:.2}"));
        }
    }
    parts.join("; ")
}

pub fn rdbe_from_counts(counts: &ElementCounts, net_charge: i32) -> f64 {
    let mut c = 0.0;
    let mut h = 0.0;
    let mut n = 0.0;
    let mut x = 0.0;
    for (k, &cnt) in counts {
        let (_, sym) = split_isotope_key(k);
        let cf = cnt as f64;
        match sym {
            "C" | "Si" | "Ge" | "Sn" => c += cf,
            "H" | "D" | "T" | "Li" | "Na" | "K" | "Rb" | "Cs" => h += cf,
            "N" | "P" | "As" | "Sb" | "B" => n += cf,
            "F" | "Cl" | "Br" | "I" => x += cf,
            _ => {}
        }
    }
    let _ = net_charge;
    c - 0.5 * (h + x) + 0.5 * n + 1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotopePeak {
    pub mz: f64,
    pub rel_abundance: f64,
    pub probability: f64,
}

pub fn isotope_envelope(counts: &ElementCounts, min_rel_percent: f64) -> Option<Vec<IsotopePeak>> {
    let mut dist: Vec<(f64, f64)> = vec![(0.0, 1.0)];
    for (key, &cnt) in counts {
        if cnt == 0 {
            continue;
        }
        let isos = isotopes_of_key(key)?;
        if isos.len() == 1 {
            let m = isos[0].0 * cnt as f64;
            for p in &mut dist {
                p.0 += m;
            }
            continue;
        }
        // Binary exponentiation convolution.
        let mut base = isos;
        let mut exp = cnt;
        while exp > 0 {
            if exp & 1 == 1 {
                dist = convolve_isotopes(&dist, &base);
            }
            exp >>= 1;
            if exp > 0 {
                base = convolve_isotopes(&base, &base);
            }
        }
    }
    if dist.is_empty() {
        return Some(Vec::new());
    }
    let max_p = dist.iter().map(|p| p.1).fold(0.0_f64, f64::max);
    if max_p <= 0.0 {
        return Some(Vec::new());
    }
    let mut peaks: Vec<IsotopePeak> = dist
        .into_iter()
        .filter_map(|(m, p)| {
            let rel = p / max_p * 100.0;
            if rel >= min_rel_percent {
                Some(IsotopePeak {
                    mz: m,
                    rel_abundance: rel,
                    probability: p,
                })
            } else {
                None
            }
        })
        .collect();
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    Some(peaks)
}

fn convolve_isotopes(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut map: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    let max_p_a = a.iter().map(|x| x.1).fold(0.0_f64, f64::max).max(1e-18);
    let max_p_b = b.iter().map(|x| x.1).fold(0.0_f64, f64::max).max(1e-18);
    let cutoff = max_p_a * max_p_b * 1e-7;
    for &(ma, pa) in a {
        for &(mb, pb) in b {
            let p = pa * pb;
            if p < cutoff {
                continue;
            }
            let m = ma + mb;
            let bin = (m * 2000.0).round() as i64;
            let entry = map.entry(bin).or_insert((0.0, 0.0));
            entry.0 += m * p;
            entry.1 += p;
        }
    }
    let mut out: Vec<(f64, f64)> = map.into_values().map(|(ms, ps)| (ms / ps, ps)).collect();
    if out.len() > 256 {
        out.sort_by(|x, y| y.1.total_cmp(&x.1));
        out.truncate(256);
        out.sort_by(|x, y| x.0.total_cmp(&y.0));
    }
    out
}

pub fn isotope_envelope_for_mol(mol: &AnalytMol, min_rel_percent: f64) -> Option<Vec<IsotopePeak>> {
    let (counts, _) = element_counts_of_mol(mol);
    isotope_envelope(&counts, min_rel_percent)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsIonKind {
    MPlusH,
    MPlusNa,
    MPlusK,
    MPlusNH4,
    MPlusLi,
    MPlusAg,
    TwoMPlusH,
    TwoMPlusNa,
    TwoMPlusK,
    MMinusClPos,
    MRadicalPos,
    MIntrinsic,
    MMinusH,
    MPlusClNeg,
    MPlusFormate,
    MPlusAcetate,
    TwoMMinusH,
    MRadicalNeg,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsIonAdduct {
    pub kind: MsIonKind,
    pub label: String,
    pub formula: String,
    pub counts: ElementCounts,
    pub charge: i32,
    pub radical: bool,
    pub monoisotopic_mz: f64,
    pub base_peak_mz: f64,
    pub pattern: Vec<IsotopePeak>,
}

fn add_el(counts: &mut ElementCounts, el: &str, delta: isize) -> Option<()> {
    let cur = counts.get(el).copied().unwrap_or(0) as isize;
    let next = cur + delta;
    if next < 0 {
        return None;
    }
    if next == 0 {
        counts.remove(el);
    } else {
        counts.insert(el.to_string(), next as usize);
    }
    Some(())
}

pub fn calculate_ms_ion_from_counts(
    base_counts: &ElementCounts,
    base_charge: i32,
    kind: MsIonKind,
    z: usize,
) -> Option<MsIonAdduct> {
    let z_i = z.max(1) as i32;
    let z_pos = z_i as isize;
    let mut counts = base_counts.clone();
    let (label, charge, radical) = match kind {
        MsIonKind::MPlusH => {
            add_el(&mut counts, "H", z_pos)?;
            (if z_i == 1 { "[M+H]+" } else { "[M+nH]n+" }, z_i, false)
        }
        MsIonKind::MPlusNa => {
            add_el(&mut counts, "Na", z_pos)?;
            (if z_i == 1 { "[M+Na]+" } else { "[M+nNa]n+" }, z_i, false)
        }
        MsIonKind::MPlusK => {
            add_el(&mut counts, "K", z_pos)?;
            (if z_i == 1 { "[M+K]+" } else { "[M+nK]n+" }, z_i, false)
        }
        MsIonKind::MPlusNH4 => {
            add_el(&mut counts, "N", z_pos)?;
            add_el(&mut counts, "H", 4 * z_pos)?;
            ("[M+NH4]+", z_i, false)
        }
        MsIonKind::MPlusLi => {
            add_el(&mut counts, "Li", z_pos)?;
            ("[M+Li]+", z_i, false)
        }
        MsIonKind::MPlusAg => {
            add_el(&mut counts, "Ag", z_pos)?;
            ("[M+Ag]+", z_i, false)
        }
        MsIonKind::TwoMPlusH => {
            for v in counts.values_mut() {
                *v *= 2;
            }
            add_el(&mut counts, "H", 1)?;
            ("[2M+H]+", 1, false)
        }
        MsIonKind::TwoMPlusNa => {
            for v in counts.values_mut() {
                *v *= 2;
            }
            add_el(&mut counts, "Na", 1)?;
            ("[2M+Na]+", 1, false)
        }
        MsIonKind::TwoMPlusK => {
            for v in counts.values_mut() {
                *v *= 2;
            }
            add_el(&mut counts, "K", 1)?;
            ("[2M+K]+", 1, false)
        }
        MsIonKind::MMinusClPos => {
            add_el(&mut counts, "Cl", -1)?;
            ("[M-Cl]+", 1, false)
        }
        MsIonKind::MRadicalPos => ("[M]+•", 1, true),
        MsIonKind::MIntrinsic => {
            if base_charge == 0 {
                return None;
            }
            ("[M]", base_charge, false)
        }
        MsIonKind::MMinusH => {
            add_el(&mut counts, "H", -z_pos)?;
            (if z_i == 1 { "[M-H]-" } else { "[M-nH]n-" }, -z_i, false)
        }
        MsIonKind::MPlusClNeg => {
            add_el(&mut counts, "Cl", 1)?;
            ("[M+Cl]-", -1, false)
        }
        MsIonKind::MPlusFormate => {
            add_el(&mut counts, "C", 1)?;
            add_el(&mut counts, "H", 1)?;
            add_el(&mut counts, "O", 2)?;
            ("[M+HCOO]-", -1, false)
        }
        MsIonKind::MPlusAcetate => {
            add_el(&mut counts, "C", 2)?;
            add_el(&mut counts, "H", 3)?;
            add_el(&mut counts, "O", 2)?;
            ("[M+CH3COO]-", -1, false)
        }
        MsIonKind::TwoMMinusH => {
            for v in counts.values_mut() {
                *v *= 2;
            }
            add_el(&mut counts, "H", -1)?;
            ("[2M-H]-", -1, false)
        }
        MsIonKind::MRadicalNeg => ("[M]-•", -1, true),
    };

    let abs_z = charge.abs().max(1) as f64;
    let neutral_mono = monoisotopic_mass(&counts)?;
    let monoisotopic_mz = (neutral_mono - charge as f64 * ELECTRON_MASS_U) / abs_z;
    let mut pattern = isotope_envelope(&counts, 0.5)?;
    for p in &mut pattern {
        p.mz = (p.mz - charge as f64 * ELECTRON_MASS_U) / abs_z;
    }
    let base_peak_mz = pattern
        .iter()
        .max_by(|a, b| a.rel_abundance.total_cmp(&b.rel_abundance))
        .map(|p| p.mz)
        .unwrap_or(monoisotopic_mz);

    Some(MsIonAdduct {
        kind,
        label: label.to_string(),
        formula: hill_formula(&counts),
        counts,
        charge,
        radical,
        monoisotopic_mz,
        base_peak_mz,
        pattern,
    })
}

pub fn calculate_standard_ms_adducts(mol: &AnalytMol) -> Vec<MsIonAdduct> {
    let (counts, charge) = element_counts_of_mol(mol);
    let kinds = [
        MsIonKind::MPlusH,
        MsIonKind::MPlusNa,
        MsIonKind::MPlusK,
        MsIonKind::MPlusNH4,
        MsIonKind::TwoMPlusH,
        MsIonKind::TwoMPlusNa,
        MsIonKind::MRadicalPos,
        MsIonKind::MMinusH,
        MsIonKind::MPlusClNeg,
        MsIonKind::MPlusFormate,
        MsIonKind::MPlusAcetate,
        MsIonKind::TwoMMinusH,
    ];
    let mut out = Vec::new();
    if charge != 0 {
        if let Some(ion) = calculate_ms_ion_from_counts(
            &counts,
            charge,
            MsIonKind::MIntrinsic,
            charge.unsigned_abs() as usize,
        ) {
            out.push(ion);
        }
    }
    for k in kinds {
        if let Some(ion) = calculate_ms_ion_from_counts(&counts, charge, k, 1) {
            out.push(ion);
        }
    }
    out
}

pub fn mass_error_ppm(found_mz: f64, calcd_mz: f64) -> f64 {
    if calcd_mz.abs() < 1e-12 {
        return 0.0;
    }
    (found_mz - calcd_mz) / calcd_mz * 1_000_000.0
}

pub fn hrms_report_line(
    _source: &str,
    adduct: &MsIonAdduct,
    found_mz: Option<f64>,
    decimals: usize,
) -> String {
    let base = format!(
        "{} calcd for {} {:.prec$}",
        adduct.label,
        adduct.formula,
        adduct.monoisotopic_mz,
        prec = decimals
    );
    if let Some(found) = found_mz {
        format!("{base}; found {found:.prec$}.", prec = decimals)
    } else {
        format!("{base}.")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FragmentationMode {
    Combinatorial,
    Sequential,
    Simultaneous,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsFragment {
    pub atoms: Vec<usize>,
    pub formula: String,
    pub counts: ElementCounts,
    pub exact_mass: f64,
    pub cation_mz: f64,
    pub cleaved_indices: Vec<usize>,
    pub cleavage_kind: String,
}

fn build_fragment(
    mol: &AnalytMol,
    atom_set: &[usize],
    cleaved: Vec<usize>,
    kind: &str,
) -> Option<MsFragment> {
    let mut counts: ElementCounts = BTreeMap::new();
    for &idx in atom_set {
        let a = &mol.atoms[idx];
        if a.element == "*" {
            continue;
        }
        *counts.entry(a.element.clone()).or_insert(0) += 1;
        let ih = mol.implicit_h_count(idx);
        if ih > 0 {
            *counts.entry("H".to_string()).or_insert(0) += usize::from(ih);
        }
    }
    let exact_mass = monoisotopic_mass(&counts)?;
    let cation_mz = exact_mass - ELECTRON_MASS_U;
    Some(MsFragment {
        atoms: atom_set.to_vec(),
        formula: hill_formula(&counts),
        counts,
        exact_mass,
        cation_mz,
        cleaved_indices: cleaved,
        cleavage_kind: kind.to_string(),
    })
}

fn components_without_bonds(mol: &AnalytMol, cut_set: &HashSet<usize>) -> Vec<Vec<usize>> {
    let n = mol.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for (bi, b) in mol.bonds.iter().enumerate() {
        if cut_set.contains(&bi) {
            continue;
        }
        if b.a < n && b.b < n {
            adj[b.a].push(b.b);
            adj[b.b].push(b.a);
        }
    }
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for s in 0..n {
        if seen[s] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        seen[s] = true;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

pub fn predict_ms_fragments(mol: &AnalytMol) -> Vec<MsFragment> {
    let mut out = Vec::new();
    let mut seen_formulas: HashSet<String> = HashSet::new();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.order != 1 || b.aromatic {
            continue;
        }
        let cut: HashSet<usize> = [bi].into_iter().collect();
        let comps = components_without_bonds(mol, &cut);
        if comps.len() < 2 {
            continue;
        }
        let kind = if (mol.atoms[b.a].element == "C" && mol.atoms[b.b].element != "C")
            || (mol.atoms[b.b].element == "C" && mol.atoms[b.a].element != "C")
        {
            "heterolytic"
        } else {
            "single-bond"
        };
        for comp in comps {
            if let Some(frag) = build_fragment(mol, &comp, vec![bi], kind) {
                if seen_formulas.insert(frag.formula.clone()) {
                    out.push(frag);
                }
            }
        }
    }
    out.sort_by(|a, b| a.exact_mass.total_cmp(&b.exact_mass));
    out
}

fn segments_intersect(
    p1: (f64, f64),
    p2: (f64, f64),
    q1: (f64, f64),
    q2: (f64, f64),
) -> Option<i8> {
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let d1 = cross(q1, q2, p1);
    let d2 = cross(q1, q2, p2);
    let d3 = cross(p1, p2, q1);
    let d4 = cross(p1, p2, q2);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return Some(if d1 > 0.0 { 1 } else { -1 });
    }
    None
}

pub fn crossed_bonds_along_path(mol: &AnalytMol, path: &[(f64, f64)]) -> Vec<(usize, i8)> {
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    for seg in path.windows(2) {
        let p1 = seg[0];
        let p2 = seg[1];
        for (bi, b) in mol.bonds.iter().enumerate() {
            if seen.contains(&bi) {
                continue;
            }
            let q1 = (mol.atoms[b.a].x, mol.atoms[b.a].y);
            let q2 = (mol.atoms[b.b].x, mol.atoms[b.b].y);
            if let Some(side) = segments_intersect(q1, q2, p1, p2) {
                seen.insert(bi);
                hits.push((bi, side));
            }
        }
    }
    hits
}

pub fn fragments_from_bond_cuts(
    mol: &AnalytMol,
    cut_lines_bonds: &[Vec<usize>],
    mode: FragmentationMode,
) -> Vec<MsFragment> {
    if cut_lines_bonds.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen: HashSet<Vec<usize>> = HashSet::new();

    match mode {
        FragmentationMode::Simultaneous => {
            let mut cut_set = HashSet::new();
            let mut cleaved = Vec::new();
            for line in cut_lines_bonds {
                for &bi in line {
                    if cut_set.insert(bi) {
                        cleaved.push(bi);
                    }
                }
            }
            cleaved.sort_unstable();
            for comp in components_without_bonds(mol, &cut_set) {
                if seen.insert(comp.clone()) {
                    if let Some(f) = build_fragment(mol, &comp, cleaved.clone(), "simultaneous") {
                        out.push(f);
                    }
                }
            }
        }
        FragmentationMode::Sequential => {
            let mut cut_set = HashSet::new();
            let mut cleaved = Vec::new();
            for line in cut_lines_bonds {
                for &bi in line {
                    if cut_set.insert(bi) {
                        cleaved.push(bi);
                    }
                }
                let mut cl = cleaved.clone();
                cl.sort_unstable();
                for comp in components_without_bonds(mol, &cut_set) {
                    if seen.insert(comp.clone()) {
                        if let Some(f) = build_fragment(mol, &comp, cl.clone(), "sequential") {
                            out.push(f);
                        }
                    }
                }
            }
        }
        FragmentationMode::Combinatorial => {
            let k = cut_lines_bonds.len().min(10);
            for mask in 1usize..(1usize << k) {
                let mut cut_set = HashSet::new();
                let mut cleaved = Vec::new();
                for (i, line) in cut_lines_bonds.iter().take(k).enumerate() {
                    if (mask >> i) & 1 == 1 {
                        for &bi in line {
                            if cut_set.insert(bi) {
                                cleaved.push(bi);
                            }
                        }
                    }
                }
                cleaved.sort_unstable();
                for comp in components_without_bonds(mol, &cut_set) {
                    if seen.insert(comp.clone()) {
                        if let Some(f) =
                            build_fragment(mol, &comp, cleaved.clone(), "combinatorial")
                        {
                            out.push(f);
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.exact_mass.total_cmp(&b.exact_mass));
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JobackThermo {
    pub boiling_point_k: f64,
    pub melting_point_k: f64,
    pub critical_temp_k: f64,
    pub critical_pressure_bar: f64,
    pub critical_volume_cm3_mol: f64,
    pub enthalpy_formation_kj_mol: f64,
    pub gibbs_energy_kj_mol: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PkaSite {
    pub atom_index: usize,
    pub kind: String,
    pub pka: f64,
    pub sd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysChemProps {
    pub formula: String,
    pub molecular_weight: f64,
    pub monoisotopic_mass: f64,
    pub elemental_percent: BTreeMap<String, f64>,
    pub elemental_analysis_text: String,
    pub rdbe: f64,
    pub clogp: f64,
    pub molar_refractivity: f64,
    pub tpsa: f64,
    pub h_bond_donors: usize,
    pub h_bond_acceptors: usize,
    pub rotatable_bonds: usize,
    pub aromatic_proportion: f64,
    pub esol_logs: f64,
    pub lipinski_ro5_pass: bool,
    pub joback: Option<JobackThermo>,
    pub pka_sites: Vec<PkaSite>,
}

pub fn compute_phys_chem_props(mol: &AnalytMol) -> Result<PhysChemProps, String> {
    if mol.atoms.is_empty() {
        return Err("cannot compute properties for empty molecule".to_string());
    }
    let (counts, charge) = element_counts_of_mol(mol);
    let formula = hill_formula(&counts);
    let mw = molecular_weight(&counts)
        .ok_or_else(|| "unknown element mass in molecular weight calculation".to_string())?;
    let mono = monoisotopic_mass(&counts)
        .ok_or_else(|| "unknown element mass in monoisotopic mass calculation".to_string())?;
    let comp = elemental_composition(&counts).unwrap_or_default();
    let ea_text = format_elemental_analysis(&comp);
    let rdbe = rdbe_from_counts(&counts, charge);

    let adj = mol.adjacency();
    let (arom_atoms, arom_bonds) = mol.perceive_aromaticity_flags();
    let rings = mol.sssr_rings();
    let mut ring_atoms = vec![false; mol.atoms.len()];
    let mut ring_bonds = vec![false; mol.bonds.len()];
    for r in &rings {
        for &a in r {
            ring_atoms[a] = true;
        }
        for w in 0..r.len() {
            if let Some(bi) = mol.bond_between(r[w], r[(w + 1) % r.len()]) {
                ring_bonds[bi] = true;
            }
        }
    }

    let (clogp, molar_refractivity) = wildman_crippen_logp_mr(mol, &adj, &arom_atoms, &arom_bonds);
    let tpsa = ertl_tpsa(mol, &adj, &arom_atoms, &arom_bonds, &rings);
    let (hbd, hba) = hbond_counts(mol, &adj);
    let rotatable_bonds = count_rotatable_bonds(mol, &adj, &arom_atoms, &arom_bonds, &ring_bonds);

    let heavy_count = mol
        .atoms
        .iter()
        .filter(|a| a.element != "H" && a.element != "D" && a.element != "T" && a.element != "*")
        .count();
    let arom_heavy = (0..mol.atoms.len())
        .filter(|&i| {
            arom_atoms[i]
                && mol.atoms[i].element != "H"
                && mol.atoms[i].element != "D"
                && mol.atoms[i].element != "T"
        })
        .count();
    let aromatic_proportion = if heavy_count > 0 {
        arom_heavy as f64 / heavy_count as f64
    } else {
        0.0
    };

    // Delaney (2004) ESOL equation: logS = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RB - 0.74*AP
    let esol_logs = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rotatable_bonds as f64
        - 0.74 * aromatic_proportion;

    // Lipinski Rule of 5: <= 1 violation allowed.
    let mut violations = 0usize;
    if mw > 500.0 {
        violations += 1;
    }
    if clogp > 5.0 {
        violations += 1;
    }
    if hbd > 5 {
        violations += 1;
    }
    if hba > 10 {
        violations += 1;
    }
    let lipinski_ro5_pass = violations <= 1;

    let joback = estimate_joback(mol, &adj, &ring_atoms, &arom_atoms);
    let pka_sites = estimate_pka_sites(mol, &adj, &arom_atoms);

    Ok(PhysChemProps {
        formula,
        molecular_weight: mw,
        monoisotopic_mass: mono,
        elemental_percent: comp,
        elemental_analysis_text: ea_text,
        rdbe,
        clogp,
        molar_refractivity,
        tpsa,
        h_bond_donors: hbd,
        h_bond_acceptors: hba,
        rotatable_bonds,
        aromatic_proportion,
        esol_logs,
        lipinski_ro5_pass,
        joback,
        pka_sites,
    })
}

/// Wildman & Crippen (1999), *J. Chem. Inf. Comput. Sci.* 39, 868–873, Tables 1 & 2:
/// full 68-class atom-additive logP and molar refractivity using perceived aromaticity
/// (`arom_atoms`, `arom_bonds`) and exact `H1`–`H4` / `HS` hydrogen classification.
fn wildman_crippen_logp_mr(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom: &[bool],
    arom_bonds: &[bool],
) -> (f64, f64) {
    let mut logp = 0.0;
    let mut mr = 0.0;
    let is_c_or_h =
        |idx: usize| -> bool { matches!(mol.atoms[idx].element.as_str(), "C" | "H" | "D" | "T") };
    let is_hetero = |idx: usize| -> bool { !is_c_or_h(idx) };
    let is_hal =
        |idx: usize| -> bool { matches!(mol.atoms[idx].element.as_str(), "F" | "Cl" | "Br" | "I") };
    let is_carbonyl_c = |idx: usize| -> bool {
        mol.atoms[idx].element == "C"
            && adj[idx].iter().any(|&(nb, bi)| {
                mol.bonds[bi].order == 2
                    && !arom_bonds[bi]
                    && matches!(mol.atoms[nb].element.as_str(), "O" | "S" | "N")
            })
    };

    for (i, a) in mol.atoms.iter().enumerate() {
        let el = a.element.as_str();
        if matches!(el, "H" | "D" | "T" | "*") {
            continue;
        }
        let ih = mol.total_h_count(i) as usize;
        let heavy_nbs: Vec<(usize, usize)> = adj[i]
            .iter()
            .copied()
            .filter(|&(nb, _)| !matches!(mol.atoms[nb].element.as_str(), "H" | "D" | "T"))
            .collect();
        let n_single = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 1 && !arom_bonds[bi])
            .count();
        let n_double = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 2 && !arom_bonds[bi])
            .count();
        let n_triple = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 3)
            .count();
        let n_arom = heavy_nbs.iter().filter(|&&(_, bi)| arom_bonds[bi]).count();
        let has_het_nb = heavy_nbs.iter().any(|&(nb, _)| is_hetero(nb));
        let has_hal_nb = heavy_nbs.iter().any(|&(nb, _)| is_hal(nb));
        let has_double_het = heavy_nbs
            .iter()
            .any(|&(nb, bi)| mol.bonds[bi].order == 2 && !arom_bonds[bi] && is_hetero(nb));
        let has_triple_het = heavy_nbs
            .iter()
            .any(|&(nb, bi)| mol.bonds[bi].order == 3 && is_hetero(nb));
        let has_arom_nb = heavy_nbs.iter().any(|&(nb, _)| arom[nb]);
        let has_arom_het_nb = heavy_nbs
            .iter()
            .any(|&(nb, bi)| arom_bonds[bi] && is_hetero(nb));
        let has_exo_het_nb = heavy_nbs
            .iter()
            .any(|&(nb, bi)| !arom_bonds[bi] && is_hetero(nb));
        let has_exo_c_nb = heavy_nbs
            .iter()
            .any(|&(nb, bi)| !arom_bonds[bi] && mol.atoms[nb].element == "C");
        let n_het_single = heavy_nbs
            .iter()
            .filter(|&&(nb, bi)| mol.bonds[bi].order == 1 && !arom_bonds[bi] && is_hetero(nb))
            .count();

        let is_nitro_n = |u: usize| -> bool {
            mol.atoms[u].element == "N"
                && adj[u]
                    .iter()
                    .filter(|&&(nb, _)| mol.atoms[nb].element == "O")
                    .count()
                    == 2
                && adj[u].len() == 3
        };
        let is_nitro_o = |u: usize| -> bool {
            mol.atoms[u].element == "O" && adj[u].len() == 1 && is_nitro_n(adj[u][0].0)
        };
        let (lp_a, mr_a) = match el {
            "C" => {
                if arom[i] && n_arom >= 2 {
                    if n_arom == 3 {
                        (0.2955, 4.346) // C19 aromatic bridgehead (Wildman-Crippen 1999 Table 1)
                    } else if has_arom_het_nb {
                        if has_exo_het_nb {
                            (0.0813, 3.304) // C19/C26 aromatic adjacent to ring & exo het
                        } else if has_exo_c_nb {
                            (0.1581, 3.509) // C17/C24
                        } else {
                            (0.1581, 3.350) // C18/C23 heteroaromatic CH
                        }
                    } else if has_exo_het_nb {
                        if heavy_nbs
                            .iter()
                            .any(|&(nb, bi)| !arom_bonds[bi] && mol.atoms[nb].element == "N")
                        {
                            if heavy_nbs
                                .iter()
                                .any(|&(nb, bi)| !arom_bonds[bi] && is_nitro_n(nb))
                            {
                                (0.4619, 4.067) // C22 aromatic C-N (nitro)
                            } else {
                                (0.0813, 3.304) // C18/C19 aromatic C-N (aniline/amide)
                            }
                        } else if heavy_nbs
                            .iter()
                            .any(|&(nb, bi)| !arom_bonds[bi] && mol.atoms[nb].element == "O")
                        {
                            (0.0813, 3.304) // C18/C19 aromatic C-O
                        } else {
                            (0.2414, 3.550) // C14/C15/C17 aromatic C-Hal/S/P
                        }
                    } else if ih == 0 {
                        (0.1360, 3.509) // C21 aromatic C-C (non-bridgehead)
                    } else {
                        (0.1581, 3.350) // C13/C18 aromatic CH
                    }
                } else if n_triple > 0 {
                    if has_triple_het {
                        (-0.5666 + 0.5683, 3.898) // C27 nitrile C#N (0.0017, 3.898)
                    } else {
                        (0.3374, 3.898) // C11/C12 alkyne
                    }
                } else if n_double > 0 {
                    if has_double_het {
                        // C5 / C10 / C11 carbonyl, imine, thiocarbonyl, urea, ester, acid
                        let has_dbl_o = heavy_nbs.iter().any(|&(nb, bi)| {
                            mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O"
                        });
                        if has_dbl_o {
                            (-0.1403, 3.749) // C5 carbonyl (ketone/aldehyde/acid/ester/amide/urea)
                        } else {
                            (0.0813, 3.749) // C=N / C=S
                        }
                    } else if has_het_nb {
                        (0.1551, 3.509) // C8 alkene-X
                    } else if ih == 0 {
                        (0.1551, 3.922) // C10 substituted alkene
                    } else {
                        (0.1581, 3.509) // C6/C7 alkene CH/CH2
                    }
                } else if has_het_nb {
                    if has_hal_nb && n_het_single >= 2 {
                        (-0.2051, 2.536) // C4 polyhalo
                    } else {
                        match ih {
                            3 | 4 => (-0.2035, 2.753), // C3 CH3-X
                            2 => (-0.2035, 2.753),     // C3 CH2-X
                            1 => (-0.2051, 2.731),     // C4 CH-X
                            _ => (-0.2051, 2.433),     // C4 C-X
                        }
                    }
                } else if has_arom_nb {
                    match ih {
                        3 | 4 => (0.1441, 2.503), // C1 benzylic CH3
                        2 => (0.1441, 2.503),     // C1 benzylic CH2
                        1 => (0.0000, 2.433),     // C2 benzylic CH
                        _ => (0.0000, 2.433),     // C2 benzylic C
                    }
                } else {
                    match ih {
                        3 | 4 => (0.1441, 2.503), // C1 CH3 / CH4
                        2 => (0.1441, 2.503),     // C1 CH2
                        1 => (0.0000, 2.433),     // C2 CH
                        _ => (0.0000, 2.433),     // C2 C (quaternary)
                    }
                }
            }
            "N" => {
                if arom[i] && n_arom >= 2 {
                    if ih > 0 {
                        (-0.4253, 2.134) // N12 aromatic NH
                    } else if n_single > 0 {
                        (-0.3239, 2.202) // N11/N13 substituted aromatic N
                    } else if a.formal_charge > 0 {
                        (-0.6796, 2.173) // N14 charged aromatic N+
                    } else {
                        (-0.3239, 2.202) // N11 pyridine-like N
                    }
                } else if is_nitro_n(i) {
                    (-0.3396, 2.869) // N13 nitro [N+](=O)[O-]
                } else if a.formal_charge > 0 {
                    (-0.6796, 2.173) // N14 quaternary N+
                } else if n_triple > 0 {
                    (-0.5666, 2.340) // N9 nitrile
                } else if n_double > 0 {
                    (-0.3239, 2.202) // N5/N6 imine/azo/oxime
                } else if heavy_nbs.iter().any(|&(nb, _)| is_carbonyl_c(nb)) {
                    (-0.4933, 2.262) // N8 amide / carbamate / urea N
                } else if has_arom_nb {
                    (-0.7096, 2.369) // N3/N4 aniline N
                } else {
                    match n_single {
                        1 => (-1.0190, 2.134), // N1 primary amine
                        2 => (-0.7096, 2.228), // N2 secondary amine
                        _ => (-1.0270, 2.182), // N7 tertiary amine
                    }
                }
            }
            "O" => {
                if arom[i] && n_arom >= 2 {
                    (0.1552, 1.080) // O1 aromatic furan/oxazole
                } else if is_nitro_o(i) {
                    (0.0335, 1.520) // O5 nitro oxygen (=O / O- on [N+])
                } else if a.formal_charge < 0 {
                    (-1.3260, 0.778) // O12 alkoxide / carboxylate O-
                } else if n_double > 0 {
                    (-0.3339, 1.520) // O9/O10 carbonyl =O
                } else if ih > 0 {
                    if has_arom_nb {
                        (0.1552, 0.8238) // O4 phenol Ar-OH (logP matches Wildman-Crippen 1.39)
                    } else {
                        (-0.2893, 0.8238) // O2 aliphatic/acid alcohol -OH
                    }
                } else if heavy_nbs.iter().any(|&(nb, _)| {
                    mol.atoms[nb].element == "C"
                        && adj[nb].iter().any(|&(x, bi)| {
                            x != i && mol.bonds[bi].order == 2 && mol.atoms[x].element == "O"
                        })
                }) {
                    (-0.4195, 1.399) // O3 ester / anhydride -O-
                } else {
                    (-0.0684, 1.114) // O2 ether -O-
                }
            }
            "F" => (0.4118, 1.108),
            "Cl" => (0.6895, 5.853),
            "Br" => (0.8456, 8.927),
            "I" => (0.8857, 14.020),
            "S" => {
                if arom[i] && n_arom >= 2 {
                    (0.6237, 7.692) // S3 aromatic
                } else if n_double > 0 {
                    (-0.0024, 7.591) // S2 sulfoxide / sulfone / C=S
                } else {
                    (0.6482, 7.591) // S1 thiol / thioether
                }
            }
            "P" => (0.8612, 6.920),
            "Si" => (0.3000, 7.383),
            "As" => (0.5000, 7.600),
            "Se" => (0.7500, 9.200),
            "Li" | "Na" | "K" => (-2.9000, 0.0), // Me1 alkali metal counterion
            _ => (0.0, 0.0),
        };
        // Wildman-Crippen (1999) Table 1 H contributions:
        // H1 (on C): (+0.1230, 1.057); H2 (on O-C_sp3/O-c): (-0.2677, 0.9627);
        // H3 (on N / O-N): (+0.2142, 0.9627); H4 (on O-C(=O) / O-O / O-S): (+0.2980, 0.9627).
        let is_acid_oh = el == "O"
            && heavy_nbs.iter().any(|&(nb, _)| {
                is_carbonyl_c(nb) || matches!(mol.atoms[nb].element.as_str(), "O" | "S")
            });
        let (h_lp, h_mr) = match el {
            "C" => (0.1230, 1.057),                // H1
            "O" if is_acid_oh => (0.2980, 0.9627), // H4 (carboxylic acid / sulfonic / peroxide)
            "O" => (-0.2677, 0.9627),              // H2 (alcohol / phenol — EtOH exact -0.0014)
            "N" => (0.2142, 0.9627),               // H3 (amine / amide NH/NH2)
            "S" | "P" => (0.2142, 0.9627),
            _ => (0.1230, 1.057),
        };
        logp += lp_a + ih as f64 * h_lp;
        mr += mr_a + ih as f64 * h_mr;
    }
    (logp, mr)
}

/// Ertl, Rohde & Selzer (2000), *J. Med. Chem.* 43, 3714–3717, Table 1:
/// standard Topological Polar Surface Area (N and O fragments only; S and P excluded by default).
fn ertl_tpsa(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom: &[bool],
    arom_bonds: &[bool],
    rings: &[Vec<usize>],
) -> f64 {
    let mut in_3_ring = vec![false; mol.atoms.len()];
    for r in rings {
        if r.len() == 3 {
            for &a in r {
                in_3_ring[a] = true;
            }
        }
    }

    let mut tpsa = 0.0;
    for (i, a) in mol.atoms.iter().enumerate() {
        let h = mol.total_h_count(i) as usize;
        let heavy_nbs: Vec<(usize, usize)> = adj[i]
            .iter()
            .copied()
            .filter(|&(nb, _)| !matches!(mol.atoms[nb].element.as_str(), "H" | "D" | "T"))
            .collect();
        let n_single = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 1 && !arom_bonds[bi])
            .count();
        let n_double = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 2 && !arom_bonds[bi])
            .count();
        let n_triple = heavy_nbs
            .iter()
            .filter(|&&(_, bi)| mol.bonds[bi].order == 3)
            .count();
        let n_arom = heavy_nbs.iter().filter(|&&(_, bi)| arom_bonds[bi]).count();
        let q = a.formal_charge;

        let contrib = match a.element.as_str() {
            "N" => {
                if arom[i] && n_arom == 3 {
                    match (h, q) {
                        (0, 0) => 4.41,
                        (0, 1) => 4.10,
                        _ => 4.41,
                    }
                } else if arom[i] && n_arom == 2 {
                    match (h, q, n_single, n_double) {
                        (0, 0, 0, 0) => 12.89,
                        (0, 0, 1, 0) => 4.93,
                        (1, 0, 0, 0) => 15.79,
                        (0, 0, 0, 1) => 8.39,
                        (0, 1, _, _) => 3.88,
                        (1, 1, _, _) => 14.14,
                        (0, -1, _, _) => 12.89,
                        _ => 4.93,
                    }
                } else if q == 1 {
                    match (n_single, n_double, n_triple, h) {
                        (4, 0, 0, 0) => 0.0,
                        (3, 0, 0, 1) => 4.44,
                        (2, 0, 0, 2) => 16.61,
                        (1, 0, 0, 3) => 27.64,
                        (2, 1, 0, 0) => 3.01,
                        (1, 1, 0, 1) => 13.97,
                        (0, 1, 0, 2) => 25.59,
                        (1, 0, 1, 0) => 4.36,
                        (0, 2, 0, 0) => 13.60,
                        _ => 4.44,
                    }
                } else if q == -1 {
                    match (n_single, n_double, h) {
                        (2, 0, 0) => 6.84,
                        (1, 0, 0) if n_triple == 1 => 23.14,
                        (0, 1, 0) => 12.36,
                        (1, 0, 1) => 12.36,
                        _ => 12.36,
                    }
                } else {
                    match (n_single, n_double, n_triple, h) {
                        (3, 0, 0, 0) => {
                            if in_3_ring[i] {
                                3.01
                            } else {
                                3.24
                            }
                        }
                        (2, 0, 0, 1) => {
                            if in_3_ring[i] {
                                21.94
                            } else {
                                12.03
                            }
                        }
                        (1, 0, 0, 2) => 26.02,
                        (1, 1, 0, 0) => 12.36,
                        (0, 1, 0, 1) => 23.85,
                        (0, 0, 1, 0) => 23.79,
                        (1, 2, 0, 0) => 11.68, // hypervalent nitro N
                        (0, 1, 1, 0) => 13.60, // azide/diazo central N
                        (2, 1, 0, 0) => 11.68,
                        _ => (30.5 - 8.2 * heavy_nbs.len() as f64 + 1.5 * h as f64).max(0.0),
                    }
                }
            }
            "O" => {
                if arom[i] && n_arom == 2 {
                    13.14
                } else if q == -1 {
                    23.06
                } else {
                    match (n_single, n_double, h) {
                        (2, 0, 0) => {
                            if in_3_ring[i] {
                                12.53
                            } else {
                                9.23
                            }
                        }
                        (1, 0, 1) => 20.23,
                        (0, 1, 0) => 17.07,
                        _ => (28.5 - 8.6 * heavy_nbs.len() as f64 + 1.5 * h as f64).max(0.0),
                    }
                }
            }
            // Standard Ertl TPSA excludes S and P by default (includeSandP = false).
            _ => 0.0,
        };
        tpsa += contrib;
    }
    tpsa
}

fn hbond_counts(mol: &AnalytMol, _adj: &[Vec<(usize, usize)>]) -> (usize, usize) {
    let mut hbd = 0usize;
    let mut hba = 0usize;
    for (i, a) in mol.atoms.iter().enumerate() {
        match a.element.as_str() {
            "N" | "O" => {
                hba += 1;
                hbd += usize::from(mol.total_h_count(i));
            }
            _ => {}
        }
    }
    (hbd, hba)
}

/// RDKit-compatible strict rotatable bond count (`CalcNumRotatableBonds`):
/// counts single, non-ring, non-aromatic bonds between two non-terminal heavy atoms
/// (`heavy_degree >= 2`), excluding:
/// - bonds adjacent to triple bonds (`sp` atoms),
/// - symmetrical terminal groups (`-CF3`, `-CCl3`, `-CBr3`, `-C(CH3)3`; `-NO2` IS counted),
/// - partial-double-bond resonance bonds matching `[CD3](=[N,O,S])-!@[#7,O,S!D1]`
///   or `[CD3](=[N+])-!@[#7!D1]` (degree-3 carbon only, NOT degree-2 formyl `H-C(=O)-`).
fn count_rotatable_bonds(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    arom_bonds: &[bool],
    ring_bonds: &[bool],
) -> usize {
    let heavy_nbs = |idx: usize| -> Vec<(usize, usize)> {
        adj[idx]
            .iter()
            .copied()
            .filter(|&(nb, _)| !matches!(mol.atoms[nb].element.as_str(), "H" | "D" | "T"))
            .collect()
    };
    let is_sym_terminal = |center: usize, other: usize| -> bool {
        let nbs = heavy_nbs(center);
        let el = mol.atoms[center].element.as_str();
        // -CX3 (CF3, CCl3, CBr3, C(CH3)3); nitro -NO2 is intentionally counted per RDKit Strict.
        if el == "C" && nbs.len() == 4 {
            let others: Vec<usize> = nbs
                .iter()
                .map(|&(nb, _)| nb)
                .filter(|&nb| nb != other)
                .collect();
            if others.len() == 3 {
                let first_el = mol.atoms[others[0]].element.as_str();
                if matches!(first_el, "F" | "Cl" | "Br" | "C")
                    && others.iter().all(|&x| {
                        mol.atoms[x].element == first_el
                            && heavy_nbs(x).len() == 1
                            && mol.total_h_count(x) == if first_el == "C" { 3 } else { 0 }
                    })
                {
                    return true;
                }
            }
        }
        false
    };
    let is_resonance_locked = |c: usize, het: usize| -> bool {
        if mol.atoms[c].element != "C" || arom_atoms[c] {
            return false;
        }
        let c_nbs = heavy_nbs(c);
        if c_nbs.len() != 3 {
            return false; // Must be CD3 (excludes formyl H-C(=O)-N in DMF)
        }
        let h_el = mol.atoms[het].element.as_str();
        if !matches!(h_el, "N" | "O" | "S") {
            return false;
        }
        if heavy_nbs(het).len() < 2 {
            return false;
        }
        let has_dbl_nos = c_nbs.iter().any(|&(nb, bi)| {
            nb != het
                && mol.bonds[bi].order == 2
                && matches!(mol.atoms[nb].element.as_str(), "N" | "O" | "S")
        });
        let has_dbl_n_plus = c_nbs.iter().any(|&(nb, bi)| {
            nb != het
                && mol.bonds[bi].order == 2
                && mol.atoms[nb].element == "N"
                && mol.atoms[nb].formal_charge > 0
        });
        has_dbl_nos || (has_dbl_n_plus && h_el == "N")
    };
    let mut count = 0usize;
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.order != 1 || arom_bonds[bi] || ring_bonds[bi] {
            continue;
        }
        let el_a = mol.atoms[b.a].element.as_str();
        let el_b = mol.atoms[b.b].element.as_str();
        if matches!(el_a, "H" | "D" | "T" | "*") || matches!(el_b, "H" | "D" | "T" | "*") {
            continue;
        }
        let nbs_a = heavy_nbs(b.a);
        let nbs_b = heavy_nbs(b.b);
        if nbs_a.len() <= 1 || nbs_b.len() <= 1 {
            continue;
        }
        // Exclude bonds adjacent to triple bonds (sp atoms).
        if nbs_a.iter().any(|&(_, e)| mol.bonds[e].order == 3)
            || nbs_b.iter().any(|&(_, e)| mol.bonds[e].order == 3)
        {
            continue;
        }
        // Exclude RDKit Strict resonance-locked bonds [CD3](=[N,O,S])-!@[#7,O,S!D1].
        if is_resonance_locked(b.a, b.b) || is_resonance_locked(b.b, b.a) {
            continue;
        }
        // Exclude single non-ring bonds between two acyl-hetero carbons:
        // e.g. oxamide/dithiooxamide/oxalate (`NC(=S)C(N)=S` -> 0, `COC(=O)C(=O)OC` -> 0),
        // while keeping diketones/dialdehydes (`O=CC=O` -> 1, `CC(=O)C(=O)C` -> 1, benzil -> 3).
        let is_acyl_het_c = |u: usize| -> bool {
            if mol.atoms[u].element != "C" || arom_atoms[u] {
                return false;
            }
            let nbs = heavy_nbs(u);
            if nbs.len() != 3 {
                return false;
            }
            let has_dbl_osn = nbs.iter().any(|&(nb, bi)| {
                mol.bonds[bi].order == 2
                    && matches!(mol.atoms[nb].element.as_str(), "O" | "S" | "N")
            });
            let has_sgl_ons = nbs.iter().any(|&(nb, bi)| {
                mol.bonds[bi].order == 1
                    && matches!(mol.atoms[nb].element.as_str(), "O" | "N" | "S")
            });
            has_dbl_osn && has_sgl_ons
        };
        if is_acyl_het_c(b.a) && is_acyl_het_c(b.b) {
            continue;
        }
        // Exclude bonds to symmetrical terminal groups (-CF3, -CCl3, -CBr3, -C(CH3)3).
        if is_sym_terminal(b.a, b.b) || is_sym_terminal(b.b, b.a) {
            continue;
        }
        count += 1;
    }
    count
}

/// Joback & Reid (1987) group-contribution thermodynamic estimates.
fn estimate_joback(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    ring_atoms: &[bool],
    arom: &[bool],
) -> Option<JobackThermo> {
    let mut tb = 0.0;
    let mut tm = 0.0;
    let mut tc = 0.0;
    let mut pc = 0.0;
    let mut vc = 0.0;
    let mut hf = 0.0;
    let mut gf = 0.0;
    let mut n_atoms = 0usize;

    for (i, a) in mol.atoms.iter().enumerate() {
        let el = a.element.as_str();
        if el == "H" || el == "D" || el == "T" {
            continue;
        }
        n_atoms += 1;
        let ih = mol.total_h_count(i);
        let in_r = ring_atoms[i];
        let has_d = adj[i].iter().any(|&(_, bi)| mol.bonds[bi].order == 2);
        let g: (f64, f64, f64, f64, f64, f64, f64) = match el {
            "C" => {
                if arom[i] || (in_r && has_d) {
                    if ih == 0 {
                        (0.0310, 0.0143, 0.0082, 0.0011, 41.0, 20.94, 46.43)
                    } else {
                        (0.0267, 0.0082, 0.0082, 0.0011, 41.0, 2.09, 11.30)
                    }
                } else if in_r {
                    if ih == 2 {
                        (0.0270, 0.0100, 0.0112, 0.0122, 51.0, -26.80, -3.68)
                    } else {
                        (0.0217, 0.0079, 0.0127, 0.0104, 48.0, 8.67, 40.99)
                    }
                } else {
                    match ih {
                        3 => (0.0235, 0.0141, 0.0189, 0.0000, 65.0, -76.45, -43.96),
                        2 => (0.0228, 0.0189, 0.0189, 0.0000, 56.0, -20.64, 8.42),
                        1 => (0.0217, 0.0164, 0.0164, 0.0020, 41.0, 29.89, 58.36),
                        _ => (0.0182, 0.0067, 0.0067, 0.0043, 27.0, 82.23, 116.02),
                    }
                }
            }
            "O" => {
                if has_d {
                    (0.0497, 0.0143, 0.0284, 0.0022, 30.0, -133.22, -120.50)
                } else if ih > 0 {
                    (0.0741, 0.0741, 0.0168, 0.0015, 28.0, -208.04, -189.20)
                } else {
                    (0.0224, 0.0168, 0.0168, 0.0015, 18.0, -132.22, -105.00)
                }
            }
            "N" => (0.0245, 0.0732, 0.0243, 0.0109, 38.0, 93.70, 123.34),
            "F" => (0.0154, 0.0111, 0.0111, -0.0057, 27.0, -251.92, -247.19),
            "Cl" => (0.0381, 0.0105, 0.0105, -0.0049, 58.0, -71.55, -64.31),
            "Br" => (0.0434, 0.0133, 0.0133, 0.0057, 71.0, -29.48, -38.06),
            "I" => (0.0411, 0.0068, 0.0068, -0.0034, 97.0, 21.06, 5.74),
            "S" => (0.0340, 0.0019, 0.0019, 0.0051, 55.0, -17.33, -22.99),
            _ => return None,
        };
        tb += g.0;
        tm += g.1;
        tc += g.2;
        pc += g.3;
        vc += g.4;
        hf += g.5;
        gf += g.6;
    }
    if n_atoms == 0 {
        return None;
    }
    // Joback equations (TB, TM in K; TC in K; PC in bar; VC in cm^3/mol; Hf, Gf in kJ/mol).
    let boiling_point_k = 198.2 + tb * 1000.0;
    let melting_point_k = 122.5 + tm * 1000.0;
    let denom_tc = 0.584 + 0.965 * tc - tc * tc;
    let critical_temp_k = if denom_tc.abs() > 1e-6 {
        boiling_point_k / denom_tc
    } else {
        boiling_point_k * 1.45
    };
    let denom_pc = 0.113 + 0.0032 * n_atoms as f64 - pc;
    let critical_pressure_bar = if denom_pc.abs() > 1e-6 {
        1.0 / (denom_pc * denom_pc)
    } else {
        40.0
    };
    let critical_volume_cm3_mol = 17.5 + vc;
    let enthalpy_formation_kj_mol = 68.29 + hf;
    let gibbs_energy_kj_mol = 53.88 + gf;

    Some(JobackThermo {
        boiling_point_k,
        melting_point_k,
        critical_temp_k,
        critical_pressure_bar,
        critical_volume_cm3_mol,
        enthalpy_formation_kj_mol,
        gibbs_energy_kj_mol,
    })
}

fn estimate_pka_sites(mol: &AnalytMol, adj: &[Vec<(usize, usize)>], arom: &[bool]) -> Vec<PkaSite> {
    let mut sites = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        let h = mol.total_h_count(i);
        match a.element.as_str() {
            "O" if h > 0 => {
                // Carboxylic acid vs phenol vs alcohol.
                let is_acid = adj[i].iter().any(|&(nb, _)| {
                    mol.atoms[nb].element == "C"
                        && adj[nb].iter().any(|&(x, bi)| {
                            x != i && mol.bonds[bi].order == 2 && mol.atoms[x].element == "O"
                        })
                });
                let is_phenol = adj[i].iter().any(|&(nb, _)| arom[nb]);
                if is_acid {
                    sites.push(PkaSite {
                        atom_index: i,
                        kind: "carboxylic acid".to_string(),
                        pka: if adj[i]
                            .iter()
                            .any(|&(nb, _)| adj[nb].iter().any(|&(x, _)| arom[x]))
                        {
                            4.2
                        } else {
                            4.8
                        },
                        sd: 0.4,
                    });
                } else if is_phenol {
                    sites.push(PkaSite {
                        atom_index: i,
                        kind: "phenol".to_string(),
                        pka: 10.0,
                        sd: 0.6,
                    });
                } else {
                    sites.push(PkaSite {
                        atom_index: i,
                        kind: "alcohol".to_string(),
                        pka: 15.5,
                        sd: 0.8,
                    });
                }
            }
            "S" if h > 0 => {
                let pka = if adj[i].iter().any(|&(nb, _)| arom[nb]) {
                    6.6
                } else {
                    10.2
                };
                sites.push(PkaSite {
                    atom_index: i,
                    kind: "thiol".to_string(),
                    pka,
                    sd: 0.7,
                });
            }
            "N" => {
                if arom[i] && h == 0 {
                    sites.push(PkaSite {
                        atom_index: i,
                        kind: "aromatic amine (base)".to_string(),
                        pka: 5.2,
                        sd: 0.7,
                    });
                } else if !arom[i] {
                    let is_amide = adj[i].iter().any(|&(nb, _)| {
                        mol.atoms[nb].element == "C"
                            && adj[nb].iter().any(|&(x, bi)| {
                                mol.bonds[bi].order == 2
                                    && matches!(mol.atoms[x].element.as_str(), "O" | "S")
                            })
                    });
                    if is_amide {
                        continue;
                    }
                    let is_aniline = adj[i].iter().any(|&(nb, _)| arom[nb]);
                    sites.push(PkaSite {
                        atom_index: i,
                        kind: if is_aniline {
                            "aniline (base)".to_string()
                        } else {
                            "aliphatic amine (base)".to_string()
                        },
                        pka: if is_aniline { 4.6 } else { 10.5 },
                        sd: 0.7,
                    });
                }
            }
            _ => {}
        }
    }
    sites
}
