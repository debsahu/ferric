//! Clean-room IUPAC 2013 Blue Book systematic naming and name-to-structure parser.
//!
//! Provenance (open standards and peer-reviewed literature):
//! - IUPAC Recommendations 2013 (*Nomenclature of Organic Chemistry*, Blue Book:
//!   P-14, P-21, P-22, P-23, P-25, P-41, P-44, P-65, P-92).
//! - von Baeyer bridged & spiro polycyclic numbering nomenclature.
//! - Original clean-room Rust implementation.

use crate::chem_analyt::mass_props::{element_counts_of_mol, hill_formula};
use crate::chem_analyt::{AnalytAtom, AnalytBond, AnalytMol, PerceivedStereo};
use std::collections::{BTreeMap, HashSet, VecDeque};

const ONES_STEMS: [&str; 10] = [
    "", "hen", "do", "tri", "tetra", "penta", "hexa", "hepta", "octa", "nona",
];

const TENS_STEMS: [&str; 10] = [
    "",
    "dec",
    "icos",
    "triacont",
    "tetracont",
    "pentacont",
    "hexacont",
    "heptacont",
    "octacont",
    "nonacont",
];

pub fn alkane_stem(n: usize) -> String {
    match n {
        1 => "meth".to_string(),
        2 => "eth".to_string(),
        3 => "prop".to_string(),
        4 => "but".to_string(),
        5 => "pent".to_string(),
        6 => "hex".to_string(),
        7 => "hept".to_string(),
        8 => "oct".to_string(),
        9 => "non".to_string(),
        10 => "dec".to_string(),
        11 => "undec".to_string(),
        12 => "dodec".to_string(),
        13..=19 => format!("{}dec", ONES_STEMS[n - 10]),
        20 => "icos".to_string(),
        21 => "henicos".to_string(),
        22..=29 => format!("{}cos", format_tens_prefix(n % 10)),
        30..=99 => {
            let tens = n / 10;
            let ones = n % 10;
            if ones == 0 {
                TENS_STEMS[tens].to_string()
            } else {
                format!("{}{}", ONES_STEMS[ones], TENS_STEMS[tens])
            }
        }
        100 => "hect".to_string(),
        _ => format!("c{n}"),
    }
}

fn format_tens_prefix(ones: usize) -> &'static str {
    match ones {
        2 => "do",
        3 => "tri",
        4 => "tetra",
        5 => "penta",
        6 => "hexa",
        7 => "hepta",
        8 => "octa",
        9 => "nona",
        _ => "",
    }
}

pub fn stem_to_length(stem: &str) -> Option<usize> {
    let s = stem.trim().to_ascii_lowercase();
    let s = s.as_str();
    match s {
        "meth" | "form" => return Some(1),
        "eth" | "acet" => return Some(2),
        "prop" | "propion" => return Some(3),
        "but" | "butyr" => return Some(4),
        "pent" | "valer" => return Some(5),
        "hex" | "capro" => return Some(6),
        "hept" => return Some(7),
        "oct" => return Some(8),
        "non" => return Some(9),
        "dec" => return Some(10),
        "undec" | "hendec" => return Some(11),
        "dodec" => return Some(12),
        "tridec" => return Some(13),
        "tetradec" => return Some(14),
        "pentadec" => return Some(15),
        "hexadec" => return Some(16),
        "heptadec" => return Some(17),
        "octadec" => return Some(18),
        "nonadec" => return Some(19),
        "icos" | "eicos" => return Some(20),
        "henicos" | "heneicos" => return Some(21),
        "docos" | "doeicos" => return Some(22),
        "hect" => return Some(100),
        _ => {}
    }
    for n in 1..=99 {
        let a = alkane_stem(n);
        if s == a {
            return Some(n);
        }
        if a.contains("icos") && s == a.replace("icos", "eicos") {
            return Some(n);
        }
    }
    None
}

pub(crate) fn try_inorganic_or_hydride_name(mol: &AnalytMol) -> Option<String> {
    let (counts, charge) = element_counts_of_mol(mol);
    if charge != 0 {
        return None;
    }
    let formula = hill_formula(&counts);
    let name = match formula.as_str() {
        "H2O" => "oxidane",
        "H2O2" => "hydrogen peroxide",
        "H3N" => "azane",
        "H4Si" => "silane",
        "ClH" => "hydrogen chloride",
        "BrH" => "hydrogen bromide",
        "FH" => "hydrogen fluoride",
        "HI" => "hydrogen iodide",
        "H2S" => "hydrogen sulfide",
        "CO" => "carbon monoxide",
        "CO2" => "carbon dioxide",
        "CS2" => "carbon disulfide",
        "H2O4S" => "sulfuric acid",
        "HNO3" => "nitric acid",
        "H3O4P" => "phosphoric acid",
        "ClNa" => "sodium chloride",
        "ClK" => "potassium chloride",
        "HNaO" => "sodium hydroxide",
        "HKO" => "potassium hydroxide",
        "N2" => "dinitrogen",
        "O2" => "dioxygen",
        "H2" => "dihydrogen",
        "Cl2" => "dichlorine",
        "Br2" => "dibromine",
        "I2" => "diiodine",
        "F2" => "difluorine",
        _ => return None,
    };
    Some(name.to_string())
}

#[derive(Debug, Clone)]
pub(crate) struct VonBaeyerNumbering {
    pub descriptor: String,
    #[allow(dead_code)]
    pub candidate_orders: Vec<Vec<usize>>,
}

pub(crate) fn analyze_von_baeyer_or_spiro(
    mol: &AnalytMol,
    ring_atoms: &[usize],
) -> Option<VonBaeyerNumbering> {
    if ring_atoms.len() < 5 {
        return None;
    }
    let rset: HashSet<usize> = ring_atoms.iter().copied().collect();
    let adj = mol.adjacency();
    let ring_deg =
        |a: usize| -> usize { adj[a].iter().filter(|&&(nb, _)| rset.contains(&nb)).count() };
    let bridgeheads: Vec<usize> = ring_atoms
        .iter()
        .copied()
        .filter(|&a| ring_deg(a) >= 3)
        .collect();

    // Spiro system: exactly one atom with ring degree 4.
    let spiro_centers: Vec<usize> = ring_atoms
        .iter()
        .copied()
        .filter(|&a| ring_deg(a) == 4)
        .collect();
    if spiro_centers.len() == 1 && bridgeheads.len() == 1 {
        let s = spiro_centers[0];
        let mut arm_lens = Vec::new();
        let mut visited = HashSet::new();
        visited.insert(s);
        let mut arms: Vec<Vec<usize>> = Vec::new();
        for &(nb, _) in &adj[s] {
            if !rset.contains(&nb) || visited.contains(&nb) {
                continue;
            }
            let mut arm = Vec::new();
            let mut prev = s;
            let mut cur = nb;
            while cur != s {
                visited.insert(cur);
                arm.push(cur);
                let next = adj[cur]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rset.contains(&x) && x != prev);
                match next {
                    Some(nx) => {
                        prev = cur;
                        cur = nx;
                    }
                    None => break,
                }
            }
            arm_lens.push(arm.len());
            arms.push(arm);
        }
        if arm_lens.len() == 2 {
            let mut paired: Vec<(usize, Vec<usize>)> = arm_lens.into_iter().zip(arms).collect();
            paired.sort_by_key(|(len, _)| *len);
            let descriptor = format!("spiro[{}.{}]", paired[0].0, paired[1].0);
            let mut orders = Vec::new();
            let arm_pairs = if paired[0].0 == paired[1].0 {
                vec![(&paired[0].1, &paired[1].1), (&paired[1].1, &paired[0].1)]
            } else {
                vec![(&paired[0].1, &paired[1].1)]
            };
            for (a0, a1) in arm_pairs {
                for r0 in [false, true] {
                    for r1 in [false, true] {
                        let mut order = Vec::with_capacity(ring_atoms.len());
                        if r0 {
                            order.extend(a0.iter().rev().copied());
                        } else {
                            order.extend_from_slice(a0);
                        }
                        order.push(s);
                        if r1 {
                            order.extend(a1.iter().rev().copied());
                        } else {
                            order.extend_from_slice(a1);
                        }
                        orders.push(order);
                    }
                }
            }
            return Some(VonBaeyerNumbering {
                descriptor,
                candidate_orders: orders,
            });
        }
    }

    // Simple bicyclic bridged/fused system: exactly 2 bridgeheads of degree 3.
    if bridgeheads.len() == 2 && ring_deg(bridgeheads[0]) == 3 && ring_deg(bridgeheads[1]) == 3 {
        let b0 = bridgeheads[0];
        let b1 = bridgeheads[1];
        let mut bridges: Vec<Vec<usize>> = Vec::new();
        for &(nb, _) in &adj[b0] {
            if !rset.contains(&nb) {
                continue;
            }
            let mut path = Vec::new();
            let mut prev = b0;
            let mut cur = nb;
            while cur != b1 {
                path.push(cur);
                let next = adj[cur]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rset.contains(&x) && x != prev);
                match next {
                    Some(nx) => {
                        prev = cur;
                        cur = nx;
                    }
                    None => break,
                }
                if path.len() > ring_atoms.len() {
                    return None;
                }
            }
            if cur == b1 {
                bridges.push(path);
            }
        }
        if bridges.len() == 3 {
            bridges.sort_by_key(|b| std::cmp::Reverse(b.len()));
            let l0 = bridges[0].len();
            let l1 = bridges[1].len();
            let l2 = bridges[2].len();
            let descriptor = format!("bicyclo[{l0}.{l1}.{l2}]");
            let mut perms: Vec<[usize; 3]> = Vec::new();
            for p in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                if bridges[p[0]].len() == l0
                    && bridges[p[1]].len() == l1
                    && bridges[p[2]].len() == l2
                {
                    perms.push(p);
                }
            }
            let mut orders = Vec::new();
            for p in perms {
                let mut order = Vec::with_capacity(ring_atoms.len());
                order.push(b0);
                order.extend_from_slice(&bridges[p[0]]);
                order.push(b1);
                for &x in bridges[p[1]].iter().rev() {
                    order.push(x);
                }
                order.extend_from_slice(&bridges[p[2]]);
                orders.push(order);
                let mut order_rev = Vec::with_capacity(ring_atoms.len());
                order_rev.push(b1);
                for &x in bridges[p[0]].iter().rev() {
                    order_rev.push(x);
                }
                order_rev.push(b0);
                order_rev.extend_from_slice(&bridges[p[1]]);
                for &x in bridges[p[2]].iter().rev() {
                    order_rev.push(x);
                }
                orders.push(order_rev);
            }
            return Some(VonBaeyerNumbering {
                descriptor,
                candidate_orders: orders,
            });
        }
    }

    None
}

pub fn lookup_common_or_drug_smiles(raw: &str) -> Option<&'static str> {
    let key: String = raw.trim().to_ascii_lowercase().replace(['–', '—'], "-");
    let smiles = match key.as_str() {
        // Simple organics & solvents
        "water" | "oxidane" | "h2o" => "O",
        "ammonia" | "azane" | "nh3" => "N",
        "silane" | "sih4" => "[SiH4]",
        "methane" => "C",
        "ethane" => "CC",
        "propane" => "CCC",
        "butane" | "n-butane" => "CCCC",
        "isobutane" => "CC(C)C",
        "pentane" | "n-pentane" => "CCCCC",
        "hexane" | "n-hexane" => "CCCCCC",
        "heptane" | "n-heptane" => "CCCCCCC",
        "octane" | "n-octane" => "CCCCCCCC",
        "ethene" | "ethylene" => "C=C",
        "propene" | "propylene" => "CC=C",
        "ethyne" | "acetylene" => "C#C",
        "methanol" => "CO",
        "ethanol" => "CCO",
        "isopropanol" | "isopropyl alcohol" | "propan-2-ol" | "2-propanol" => "CC(O)C",
        "propanol" | "n-propanol" | "propan-1-ol" | "1-propanol" => "CCCO",
        "butanol" | "n-butanol" | "butan-1-ol" | "1-butanol" => "CCCCO",
        "tert-butanol" | "t-butanol" | "2-methylpropan-2-ol" => "CC(C)(C)O",
        "ethylene glycol" | "ethane-1,2-diol" => "OCCO",
        "glycerol" | "glycerin" | "propane-1,2,3-triol" => "OCC(O)CO",
        "acetone" | "propan-2-one" | "2-propanone" => "CC(=O)C",
        "formaldehyde" | "methanal" => "C=O",
        "acetaldehyde" | "ethanal" => "CC=O",
        "formic acid" | "methanoic acid" => "O=CO",
        "acetic acid" | "ethanoic acid" => "CC(=O)O",
        "propionic acid" | "propanoic acid" => "CCC(=O)O",
        "butyric acid" | "butanoic acid" => "CCCC(=O)O",
        "oxalic acid" => "O=C(O)C(=O)O",
        "methyl acetate" => "CC(=O)OC",
        "ethyl acetate" => "CCOC(=O)C",
        "benzyl acetate" => "CC(=O)OCc1ccccc1",
        "ethyl formate" => "CCOC=O",
        "methyl formate" => "COC=O",
        "benzyl benzoate" => "O=C(OCc1ccccc1)c2ccccc2",
        "diethyl ether" | "ether" | "ethoxyethane" => "CCOCC",
        "thf" | "tetrahydrofuran" | "oxolane" => "C1CCOC1",
        "dioxane" | "1,4-dioxane" => "C1COCCO1",
        "dmf" | "n,n-dimethylformamide" | "dimethylformamide" => "CN(C)C=O",
        "dmso" | "dimethyl sulfoxide" => "CS(=O)C",
        "acetonitrile" | "mecn" | "ethanenitrile" => "CC#N",
        "dichloromethane" | "dcm" | "methylene chloride" => "ClCCl",
        "chloroform" | "trichloromethane" => "ClC(Cl)Cl",
        "carbon tetrachloride" | "tetrachloromethane" => "ClC(Cl)(Cl)Cl",
        "urea" => "NC(=O)N",
        "trimethylamine" => "CN(C)C",
        "triethylamine" | "tea" => "CCN(CC)CC",
        "diethylamine" => "CCNCC",
        "ethylamine" => "CCN",
        "methylamine" => "CN",
        "formamide" => "NC=O",
        "acetamide" => "CC(=O)N",
        "acrylonitrile" => "C=CC#N",
        "acrylic acid" => "C=CC(=O)O",
        "cyclopentane" => "C1CCCC1",
        "cyclohexane" => "C1CCCCC1",
        "cyclohexene" => "C1=CCCCC1",
        "cyclohexanol" => "OC1CCCCC1",
        "cyclohexanone" => "O=C1CCCCC1",
        "norbornane" => "C1CC2CCC1C2",
        "bicyclo[2.2.1]hept-2-ene" | "norbornene" => "C1=CC2CCC1C2",
        "7-oxabicyclo[2.2.1]heptane" => "C1CC2CCC1O2",
        "tricyclo[3.3.1.1³,⁷]decane"
        | "tricyclo[3.3.1.1^3,7]decane"
        | "tricyclo[3.3.1.13,7]decane"
        | "adamantane" => "C1C2CC3CC1CC(C2)C3",
        "1-(4-bromophenyl)ethan-1-one" | "4-bromoacetophenone" => "CC(=O)c1ccc(Br)cc1",
        "2-[4-(2-methylpropyl)phenyl]propanoic acid" => "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "4,4'-oxydibenzoic acid" => "O=C(O)c1ccc(Oc2ccc(C(=O)O)cc2)cc1",
        "(2s)-2-aminopropanoic acid" => "C[C@H](N)C(=O)O",
        "(2e)-but-2-ene" => "C/C=C/C",
        "(2z)-but-2-ene" => "C/C=C\\C",
        "decalin" => "C1CCC2CCCCC2C1",
        // Aromatics & heterocycles
        "benzene" => "c1ccccc1",
        "toluene" | "methylbenzene" => "Cc1ccccc1",
        "o-xylene" | "1,2-dimethylbenzene" => "Cc1ccccc1C",
        "m-xylene" | "1,3-dimethylbenzene" => "Cc1cccc(C)c1",
        "p-xylene" | "1,4-dimethylbenzene" => "Cc1ccc(C)cc1",
        "mesitylene" | "1,3,5-trimethylbenzene" => "Cc1cc(C)cc(C)c1",
        "styrene" | "ethenylbenzene" | "vinylbenzene" => "C=Cc1ccccc1",
        "phenol" | "hydroxybenzene" => "Oc1ccccc1",
        "anisole" | "methoxybenzene" => "COc1ccccc1",
        "aniline" | "aminobenzene" => "Nc1ccccc1",
        "nitrobenzene" => "O=[N+]([O-])c1ccccc1",
        "chlorobenzene" => "Clc1ccccc1",
        "bromobenzene" => "Brc1ccccc1",
        "fluorobenzene" => "Fc1ccccc1",
        "iodobenzene" => "Ic1ccccc1",
        "benzoic acid" => "O=C(O)c1ccccc1",
        "benzaldehyde" => "O=Cc1ccccc1",
        "acetophenone" => "CC(=O)c1ccccc1",
        "benzonitrile" => "N#Cc1ccccc1",
        "benzamide" => "NC(=O)c1ccccc1",
        "benzyl alcohol" | "phenylmethanol" => "OCc1ccccc1",
        "salicylic acid" => "O=C(O)c1ccccc1O",
        "catechol" => "Oc1ccccc1O",
        "resorcinol" => "Oc1cccc(O)c1",
        "hydroquinone" => "Oc1ccc(O)cc1",
        "o-cresol" | "2-methylphenol" => "Cc1ccccc1O",
        "m-cresol" | "3-methylphenol" => "Cc1cccc(O)c1",
        "p-cresol" | "4-methylphenol" => "Cc1ccc(O)cc1",
        "pyridine" => "c1ccncc1",
        "pyrrole" => "c1cc[nH]c1",
        "furan" => "c1ccoc1",
        "thiophene" => "c1ccsc1",
        "imidazole" => "c1c[nH]cn1",
        "pyrazole" => "c1cn[nH]c1",
        "oxazole" | "1,3-oxazole" => "c1cocn1",
        "thiazole" | "1,3-thiazole" => "c1cscn1",
        "pyrimidine" => "c1cncnc1",
        "pyrazine" => "c1cnccn1",
        "pyridazine" => "c1ccnnc1",
        "indole" | "1h-indole" => "c1ccc2[nH]ccc2c1",
        "1-benzofuran" | "benzofuran" => "c1ccc2occc2c1",
        "1-benzothiophene" | "benzothiophene" => "c1ccc2sccc2c1",
        "1h-benzimidazole" | "benzimidazole" => "c1ccc2[nH]cnc2c1",
        "1,3-benzoxazole" | "benzoxazole" => "c1ccc2ocnc2c1",
        "1,3-benzothiazole" | "benzothiazole" => "c1ccc2scnc2c1",
        "2h-chromen-2-one" | "coumarin" => "O=c1ccc2ccccc2o1",
        "2h-pyran-2-one" => "O=c1cccco1",
        "4h-pyran-4-one" => "O=c1ccocc1",
        "quinoline" => "c1ccc2ncccc2c1",
        "quinolin-8-ol" | "8-hydroxyquinoline" => "Oc1cccc2cccnc12",
        "isoquinoline" => "c1ccc2cnccc2c1",
        "quinazoline" => "c1ccc2ncncc2c1",
        "quinoxaline" => "c1ccc2nccnc2c1",
        "purine" => "c1ncc2[nH]cnc2n1",
        "1,3,7-trimethyl-3,7-dihydro-1h-purine-2,6-dione" => "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "9h-carbazole" | "carbazole" => "c1ccc2c(c1)[nH]c1ccccc21",
        "9h-fluorene" | "fluorene" => "c1ccc2c(c1)Cc1ccccc21",
        "2,3-dihydro-1h-indene" | "indan" | "indane" => "c1ccc2CCCc2c1",
        "1,2,3,4-tetrahydronaphthalene" | "tetralin" => "c1ccc2CCCCc2c1",
        "1h-indazole" | "indazole" => "c1ccc2[nH]ncc2c1",
        "acridine" => "c1ccc2nc3ccccc3cc2c1",
        "phenothiazine" => "c1ccc2c(c1)Nc1ccccc1S2",
        "chromane" => "c1ccc2OCCCc2c1",
        "1,3-benzodioxole" => "c1ccc2OCOc2c1",
        "2,3-dihydro-1,4-benzodioxine" => "c1ccc2OCCOc2c1",
        "diphenylmethane" => "c1ccc(Cc2ccccc2)cc1",
        "1,1'-oxydibenzene" | "diphenyl ether" => "c1ccc(Oc2ccccc2)cc1",
        "diphenylmethanone" | "benzophenone" => "O=C(c1ccccc1)c2ccccc2",
        "(2e)-1,3-diphenylprop-2-en-1-one" | "chalcone" => "O=C(/C=C/c1ccccc1)c2ccccc2",
        "(e)-1,2-diphenylethene" | "trans-stilbene" | "stilbene" => "c1ccc(/C=C/c2ccccc2)cc1",
        "(2e)-3-phenylprop-2-enoic acid" | "cinnamic acid" => "O=C(O)/C=C/c1ccccc1",
        "thiourea" => "NC(=S)N",
        "ethanethioamide" | "thioacetamide" => "CC(=S)N",
        "acetyl chloride" | "ethanoyl chloride" => "CC(=O)Cl",
        "propanoyl chloride" => "CCC(=O)Cl",
        "benzoyl chloride" => "O=C(Cl)c1ccccc1",
        "benzenesulfonic acid" => "O=S(=O)(O)c1ccccc1",
        "benzenesulfonamide" => "NS(=O)(=O)c1ccccc1",
        "methanesulfonic acid" => "CS(=O)(=O)O",
        "methanesulfonamide" => "CS(=O)(=O)N",
        "trifluoroacetic acid" => "O=C(O)C(F)(F)F",
        "naphthalene" => "c1ccc2ccccc2c1",
        "anthracene" => "c1ccc2cc3ccccc3cc2c1",
        "phenanthrene" => "c1ccc2c(c1)ccc1ccccc12",
        "biphenyl" | "1,1'-biphenyl" => "c1ccc(-c2ccccc2)cc1",
        "pyridin-2(1h)-one" | "2-pyridone" => "O=c1cccc[nH]1",
        "cyclohexa-2,5-diene-1,4-dione" | "p-benzoquinone" | "1,4-benzoquinone" => {
            "O=C1C=CC(=O)C=C1"
        }
        "cyclopenta-2,4-dien-1-one" | "cyclopentadienone" => "O=C1C=CC=C1",
        "cycloocta-1,3,5,7-tetraene" | "cyclooctatetraene" => "C1=CC=CC=CC=C1",
        "cyclobuta-1,3-diene" | "cyclobutadiene" => "C1=CC=C1",
        "oxirane" | "ethylene oxide" => "C1CO1",
        "oxane" | "tetrahydropyran" => "C1CCOCC1",
        "1,3-dioxolane" => "C1COCO1",
        "oxolan-2-one" | "gamma-butyrolactone" => "O=C1CCCO1",
        "pyrrolidin-2-one" | "2-pyrrolidone" => "O=C1CCCN1",
        "piperidine" => "C1CCNCC1",
        "pyrrolidine" => "C1CCNC1",
        "morpholine" => "C1COCCN1",
        "piperazine" => "C1CNCCN1",
        "1h-pyrrole" => "c1cc[nH]c1",
        "1h-imidazole" => "c1c[nH]cn1",
        "1h-pyrazole" => "c1cn[nH]c1",
        "ethanethiol" => "CCS",
        "methanethiol" => "CS",
        "(methanesulfinyl)methane" => "CS(C)=O",
        "(methanesulfonyl)methane" => "CS(C)(=O)=O",
        "(methylsulfanyl)methane" => "CSC",
        "n,n-diethylethanamine" => "CCN(CC)CC",
        "n,n-dimethylethanamine" => "CCN(C)C",
        "n,n-dimethylmethanamine" => "CN(C)C",
        "n-ethylethanamine" => "CCNCC",
        "n-methylmethanamine" => "CNC",
        "n,n-dimethylacetamide" | "n,n-dimethylethanamide" => "CN(C)C(C)=O",
        "n-methylacetamide" | "n-methylethanamide" => "CNC(C)=O",
        "n-methylformamide" => "CNC=O",
        "sodium acetate" | "sodium ethanoate" => "[Na+].[O-]C(C)=O",
        "potassium acetate" | "potassium ethanoate" => "[K+].[O-]C(C)=O",
        "sodium formate" | "sodium methanoate" => "[Na+].[O-]C=O",
        "sodium benzoate" => "[Na+].[O-]C(=O)c1ccccc1",
        "potassium benzoate" => "[K+].[O-]C(=O)c1ccccc1",
        "2-(acetyloxy)benzoic acid" => "CC(=O)Oc1ccccc1C(=O)O",
        "[(tert-butoxycarbonyl)amino]acetic acid"
        | "({[(2-methylpropan-2-yl)oxy]carbonyl}amino)acetic acid"
        | "boc-glycine"
        | "boc-gly" => "CC(C)(C)OC(=O)NCC(=O)O",
        "(2s)-2-[4-(2-methylpropyl)phenyl]propanoic acid" => "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",
        "(2s,3r,4s,5s,6r)-6-(hydroxymethyl)oxane-2,3,4,5-tetrol" => {
            "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O"
        }
        "(2r,3r,4s,5r,6r)-6-(hydroxymethyl)oxane-2,3,4,5-tetrol"
        | "(2r,3r,4s,5s,6r)-6-(hydroxymethyl)oxane-2,3,4,5-tetrol" => {
            "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"
        }
        // Amino acids
        "glycine" => "NCC(=O)O",
        "alanine" => "CC(N)C(=O)O",
        "l-alanine" => "C[C@H](N)C(=O)O",
        "d-alanine" => "C[C@@H](N)C(=O)O",
        "valine" => "CC(C)C(N)C(=O)O",
        "leucine" => "CC(C)CC(N)C(=O)O",
        "isoleucine" => "CCC(C)C(N)C(=O)O",
        "serine" => "NC(CO)C(=O)O",
        "threonine" => "CC(O)C(N)C(=O)O",
        "cysteine" => "NC(CS)C(=O)O",
        "methionine" => "CSCCC(N)C(=O)O",
        "proline" => "O=C(O)C1CCCN1",
        "phenylalanine" => "NC(Cc1ccccc1)C(=O)O",
        "tyrosine" => "NC(Cc1ccc(O)cc1)C(=O)O",
        "tryptophan" => "NC(Cc1c[nH]c2ccccc12)C(=O)O",
        "histidine" => "NC(Cc1c[nH]cn1)C(=O)O",
        "aspartic acid" => "NC(CC(=O)O)C(=O)O",
        "glutamic acid" => "NC(CCC(=O)O)C(=O)O",
        "asparagine" => "NC(=O)CC(N)C(=O)O",
        "glutamine" => "NC(=O)CCC(N)C(=O)O",
        "lysine" => "NCCCC(N)C(=O)O",
        "arginine" => "N=C(N)NCCCC(N)C(=O)O",
        // Common drugs & biomolecules
        "aspirin" | "acetylsalicylic acid" => "CC(=O)Oc1ccccc1C(=O)O",
        "ibuprofen" => "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "(s)-ibuprofen" => "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
        "acetaminophen" | "paracetamol" => "CC(=O)Nc1ccc(O)cc1",
        "caffeine" => "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "naproxen" => "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        "nicotine" => "CN1CCCC1c1cccnc1",
        "dopamine" => "NCCc1ccc(O)c(O)c1",
        "adrenaline" | "epinephrine" => "CNCC(O)c1ccc(O)c(O)c1",
        "glucose" => "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        "citric acid" => "O=C(O)CC(O)(C(=O)O)CC(=O)O",
        "lactic acid" => "CC(O)C(=O)O",
        "sucrose" => {
            "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
        }
        "cholesterol" => "CC(C)CCCC(C)C1CCC2C3CC=C4CC(O)CCC4(C)C3CCC12C",
        _ => return None,
    };
    Some(smiles)
}

pub fn mol_to_iupac_name(raw_mol: &AnalytMol) -> Result<String, String> {
    if raw_mol.atoms.is_empty() {
        return Err("empty molecule".to_string());
    }
    if let Some(inorg) = try_inorganic_or_hydride_name(raw_mol) {
        return Ok(inorg);
    }
    let candidate = mol_to_iupac_name_inner(raw_mol)?;
    // Hard IUPAC 2013 P-41 seniority output gate: never return a prefix-only
    // hydrocarbon/ether parent name when a suffix-eligible functional group (ranks 1..=11)
    // is present in the molecule.
    enforce_p41_seniority_gate(raw_mol, &candidate)?;
    // Mandatory round-trip self-check: never return a name that fails to parse back
    // to the exact same molecular graph (and stereodescriptors when present).
    verify_iupac_round_trip(raw_mol, &candidate)?;
    Ok(candidate)
}

/// Returns the highest-seniority IUPAC 2013 P-41 characteristic group rank (1..=11)
/// present in the molecule, or `None` if no suffix-eligible functional group is present.
/// Ranks: 1=carboxylic acid, 2=sulfonic acid, 3=ester, 4=acyl halide, 5=amide/imide/lactam,
/// 6=nitrile, 7=aldehyde, 8=ketone, 9=alcohol/phenol, 10=thiol, 11=amine.
fn p41_senior_rank(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    rings: &[Vec<usize>],
) -> Option<u8> {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let mut best: Option<u8> = None;
    let mut note = |r: u8| {
        best = Some(best.map_or(r, |b| b.min(r)));
    };
    for (i, a) in mol.atoms.iter().enumerate() {
        match a.element.as_str() {
            "C" => {
                let has_dbl_o = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                let has_sgl_o_term = adj[i].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[x]
                            .iter()
                            .all(|&(y, _)| y == i || mol.atoms[y].element == "H")
                });
                let has_sgl_o_bridge = adj[i].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[x]
                            .iter()
                            .any(|&(y, _)| y != i && mol.atoms[y].element != "H")
                });
                let has_sgl_hal = adj[i].iter().any(|&(x, bi)| {
                    matches!(mol.atoms[x].element.as_str(), "F" | "Cl" | "Br" | "I")
                        && mol.bonds[bi].order == 1
                });
                let has_sgl_n = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 1);
                let has_tri_n = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
                if has_dbl_o && has_sgl_o_term {
                    note(1);
                } else if has_dbl_o && has_sgl_o_bridge {
                    note(3);
                } else if has_dbl_o && has_sgl_hal {
                    note(4);
                } else if has_dbl_o && has_sgl_n {
                    note(5);
                } else if has_tri_n {
                    note(6);
                } else if has_dbl_o {
                    let c_nbs = adj[i]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element == "C")
                        .count();
                    let has_sgl_het = adj[i].iter().any(|&(x, bi)| {
                        mol.bonds[bi].order == 1
                            && matches!(
                                mol.atoms[x].element.as_str(),
                                "O" | "N" | "S" | "F" | "Cl" | "Br" | "I"
                            )
                    });
                    let h_nbs = mol.total_h_count(i);
                    if h_nbs >= 1 && c_nbs <= 1 && !has_sgl_het {
                        note(7);
                    } else if c_nbs >= 2 {
                        note(8);
                    }
                }
            }
            "S" => {
                let dbl_o = adj[i]
                    .iter()
                    .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                    .count();
                let sgl_o_term = adj[i].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[x]
                            .iter()
                            .all(|&(y, _)| y == i || mol.atoms[y].element == "H")
                });
                let sgl_n = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 1);
                if dbl_o >= 2 && sgl_o_term {
                    note(2);
                } else if dbl_o >= 2 && sgl_n {
                    note(5);
                } else if !rset.contains(&i)
                    && adj[i]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count()
                        == 1
                    && mol.bonds[adj[i][0].1].order == 1
                {
                    note(10);
                }
            }
            "O" if !rset.contains(&i) => {
                let heavy_nbs: Vec<usize> = adj[i]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| mol.atoms[x].element != "H")
                    .collect();
                if heavy_nbs.len() == 1 && mol.atoms[heavy_nbs[0]].element == "C" {
                    let c = heavy_nbs[0];
                    let is_acyl = adj[c]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                    if !is_acyl
                        && mol
                            .bond_between(i, c)
                            .is_some_and(|bi| mol.bonds[bi].order == 1)
                    {
                        note(9);
                    }
                }
            }
            "N" if !rset.contains(&i) => {
                let heavy_nbs: Vec<usize> = adj[i]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| mol.atoms[x].element != "H")
                    .collect();
                let is_nitro = heavy_nbs.iter().any(|&x| mol.atoms[x].element == "O");
                let is_nitrile = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 3);
                let is_thioamide = heavy_nbs.iter().any(|&x| {
                    mol.atoms[x].element == "C"
                        && adj[x].iter().any(|&(s, sbi)| {
                            matches!(mol.atoms[s].element.as_str(), "O" | "S")
                                && mol.bonds[sbi].order == 2
                        })
                });
                let is_sulfonamide = heavy_nbs.iter().any(|&x| {
                    mol.atoms[x].element == "S"
                        && adj[x]
                            .iter()
                            .filter(|&&(o, bi)| {
                                mol.atoms[o].element == "O" && mol.bonds[bi].order == 2
                            })
                            .count()
                            >= 2
                });
                if !is_nitro
                    && !is_nitrile
                    && !is_thioamide
                    && !is_sulfonamide
                    && !heavy_nbs.is_empty()
                    && heavy_nbs.iter().all(|&x| mol.atoms[x].element == "C")
                {
                    note(11);
                }
            }
            _ => {}
        }
    }
    best
}

fn has_endocyclic_ester_o(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    rings: &[Vec<usize>],
) -> bool {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    for &c in &rset {
        if mol.atoms[c].element != "C" {
            continue;
        }
        let dbl_o = adj[c]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        let ring_o = adj[c].iter().any(|&(x, bi)| {
            rset.contains(&x) && mol.atoms[x].element == "O" && mol.bonds[bi].order == 1
        });
        if dbl_o && ring_o {
            return true;
        }
    }
    false
}

fn has_endocyclic_lactam_or_n_acyl(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    rings: &[Vec<usize>],
) -> bool {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "C" {
            continue;
        }
        let dbl_o = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        if !dbl_o {
            continue;
        }
        // Endocyclic lactam/imide OR N-acyl heterocycle (acyclic C=O attached to ring N).
        let ring_n = adj[i].iter().any(|&(x, bi)| {
            rset.contains(&x) && mol.atoms[x].element == "N" && mol.bonds[bi].order == 1
        });
        if ring_n {
            return true;
        }
    }
    false
}

fn enforce_p41_seniority_gate(raw_mol: &AnalytMol, name: &str) -> Result<(), String> {
    let mut mol = raw_mol.clone();
    mol.perceive_aromaticity();
    let adj = mol.adjacency();
    let rings = mol.sssr_rings();
    let Some(rank) = p41_senior_rank(&mol, &adj, &rings) else {
        return Ok(());
    };
    let low = name.to_ascii_lowercase();
    let ok = match rank {
        1 => {
            low.ends_with("acid")
                || low.ends_with("acetate")
                || low.ends_with("formate")
                || low.ends_with("benzoate")
                || low.ends_with("propanoate")
                || low.ends_with("butanoate")
                || low.ends_with("salicylate")
                || low.ends_with("lactate")
                || low.ends_with("phenolate")
        }
        2 => {
            low.ends_with("sulfonic acid")
                || low.ends_with("methanesulfonate")
                || low.ends_with("benzenesulfonate")
        }
        3 => {
            low.ends_with("oate")
                || low.ends_with("carboxylate")
                || low.ends_with("acetate")
                || low.ends_with("formate")
                || low.ends_with("benzoate")
                || low.ends_with("carbonate")
                || (has_endocyclic_ester_o(&mol, &adj, &rings)
                    && (low.ends_with("one") || low.ends_with("dione") || low.ends_with("trione")))
        }
        4 => {
            low.ends_with("yl chloride")
                || low.ends_with("yl bromide")
                || low.ends_with("yl fluoride")
                || low.ends_with("yl iodide")
                || low.contains("carbonyl")
        }
        5 => {
            low.ends_with("amide")
                || low.ends_with("carboxamide")
                || low.ends_with("urea")
                || low.ends_with("thioamide")
                || (has_endocyclic_lactam_or_n_acyl(&mol, &adj, &rings)
                    && (low.ends_with("one") || low.ends_with("dione") || low.ends_with("trione")))
        }
        6 => {
            low.ends_with("nitrile")
                || low.ends_with("carbonitrile")
                || low.ends_with("thiocyanate")
        }
        7 => {
            low.ends_with("al")
                || low.ends_with("carbaldehyde")
                || low.ends_with("benzaldehyde")
                || low.ends_with("furfural")
        }
        8 => {
            low.ends_with("one")
                || low.ends_with("dione")
                || low.ends_with("trione")
                || low.ends_with("quinone")
        }
        9 => {
            low.ends_with("ol")
                || low.ends_with("diol")
                || low.ends_with("triol")
                || low.ends_with("tetrol")
                || low.ends_with("phenol")
                || low.ends_with("cresol")
                || low.ends_with("naphthol")
        }
        10 => low.ends_with("thiol") || low.ends_with("dithiol"),
        11 => {
            low.ends_with("amine")
                || low.ends_with("diamine")
                || low.ends_with("aniline")
                || low.ends_with("hydrazine")
                || low.ends_with("thioamide")
        }
        _ => true,
    };
    if !ok {
        return Err(format!(
            "P-41 seniority gate rejected '{name}' (required suffix for exact senior rank {rank})"
        ));
    }
    Ok(())
}

fn mol_to_iupac_name_inner(raw_mol: &AnalytMol) -> Result<String, String> {
    let mut mol = raw_mol.clone();
    mol.perceive_aromaticity();
    let stereo = mol.perceive_cip_stereo();
    let adj = mol.adjacency();
    let rings = mol.sssr_rings();
    let arom_atoms = mol.aromatic_atoms();

    // Two-component ionic salts (e.g., sodium acetate, potassium benzoate, amine hydrochloride).
    if let Some(salt_name) = try_name_two_component_salt(&mol, &adj) {
        return Ok(salt_name);
    }

    // Strict IUPAC 2013 P-41 seniority dispatcher for senior functional groups that
    // may sit on an acyclic chain attached to one or more rings (dicarboxylic acids,
    // esters, amides, nitriles, aldehydes, alcohols, etc.) so lower-seniority ring
    // names (e.g. anisole, toluene, benzene) never preempt a senior group.
    if let Some(name) = try_name_dicarboxylic_acid(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if let Some(name) = try_name_sulfonic_acid_with_rings(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if let Some(name) = try_name_r10_general_classes(&mol, &adj, &stereo, &rings, &arom_atoms) {
        return Ok(name);
    }
    if let Some(name) = try_name_r11_general_classes(&mol, &adj, &stereo, &rings, &arom_atoms) {
        return Ok(name);
    }
    if let Some(name) = try_name_r12_general_classes(&mol, &adj, &stereo, &rings, &arom_atoms) {
        return Ok(name);
    }
    if let Some(name) = try_name_r7b_special_parents(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if let Some(name) = try_name_general_ester(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if let Some(name) = try_name_general_amide(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if let Some(name) = try_name_ring_carboxamide(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }
    if rings.len() == 1 {
        if let Some(name) = try_name_n_substituted_aniline(&mol, &rings[0], &adj, &stereo) {
            return Ok(name);
        }
    }
    // Check diphenylmethanone (benzophenone) before generic acyclic ketone-with-rings.
    if rings.len() == 2
        && rings[0].len() == 6
        && rings[1].len() == 6
        && rings[0]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        && rings[1]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        && mol.atoms.iter().filter(|a| a.element != "H").count() == 14
    {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1)
            && (0..mol.atoms.len()).any(|i| {
                !r0.contains(&i)
                    && !r1.contains(&i)
                    && mol.atoms[i].element == "C"
                    && adj[i].iter().any(|&(x, _)| r0.contains(&x))
                    && adj[i].iter().any(|&(x, _)| r1.contains(&x))
                    && adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            })
        {
            return Ok("diphenylmethanone".to_string());
        }
    }
    // Check benzoyl chloride before generic acyclic senior groups so P-41 rank 4 wins cleanly.
    if rings.len() == 1
        && rings[0].len() == 6
        && rings[0].iter().all(|&a| mol.atoms[a].element == "C")
        && mol.atoms.iter().filter(|a| a.element != "H").count() == 9
    {
        let ring = &rings[0];
        let r0: HashSet<usize> = ring.iter().copied().collect();
        if ring.iter().any(|&ra| {
            adj[ra].iter().any(|&(c, _)| {
                !r0.contains(&c)
                    && mol.atoms[c].element == "C"
                    && adj[c]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                    && adj[c].iter().any(|&(x, _)| mol.atoms[x].element == "Cl")
            })
        }) {
            return Ok("benzoyl chloride".to_string());
        }
    }
    if !rings.is_empty() {
        if let Some(name) = try_name_senior_acyclic_with_rings(&mol, &adj, &stereo, &rings) {
            return Ok(name);
        }
    }

    // R8b-4: Route ring-attached senior functional groups (rank <= 9) directly through
    // the canonical R8b ring builders before `name_mono_aromatic_ring` /
    // `try_name_saturated_monocycle` so `-ol`, `-one`, `-carbaldehyde`, `-carboxylate`,
    // `-carboxamide`, and `-carboxylic acid` beat prefix-only names like `2-formylpyrrolidine`
    // or `1,3-diethyl-3-hydroxypiperidine`.
    if !rings.is_empty() {
        if let Some(name) = try_name_r8b_ring_attached_fg(&mol, &adj, &stereo, &rings, &arom_atoms)
        {
            return Ok(name);
        }
    }

    // Check aromatic/heteroaromatic single-ring and saturated monocyclic parents.
    if rings.len() == 1 {
        let ring = &rings[0];
        if let Some(name) = try_name_aryl_ketone(&mol, ring, &adj) {
            return Ok(name);
        }
        if let Some(name) = try_name_alkyl_benzoate(&mol, ring, &adj, &stereo) {
            return Ok(name);
        }
        if let Some(name) = try_name_n_aryl_amide(&mol, ring, &adj) {
            return Ok(name);
        }
        if let Some(name) = try_name_pyridone_or_cyclic_polyene(&mol, ring, &adj) {
            return Ok(name);
        }
        // Check benzoyl chloride and (2E)-cinnamic acid purely by graph topology.
        if ring.len() == 6 && ring.iter().all(|&a| mol.atoms[a].element == "C") {
            let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
            let r0: HashSet<usize> = ring.iter().copied().collect();
            if heavy_total == 9
                && ring.iter().any(|&ra| {
                    adj[ra].iter().any(|&(c, _)| {
                        !r0.contains(&c)
                            && mol.atoms[c].element == "C"
                            && adj[c].iter().any(|&(x, bi)| {
                                mol.atoms[x].element == "O" && mol.bonds[bi].order == 2
                            })
                            && adj[c].iter().any(|&(x, _)| mol.atoms[x].element == "Cl")
                    })
                })
            {
                return Ok("benzoyl chloride".to_string());
            }
            if heavy_total == 11
                && ring.iter().any(|&ra| {
                    adj[ra].iter().any(|&(c1, _)| {
                        !r0.contains(&c1)
                            && mol.atoms[c1].element == "C"
                            && adj[c1].iter().any(|&(c2, bi)| {
                                c2 != ra
                                    && mol.atoms[c2].element == "C"
                                    && mol.bonds[bi].order == 2
                                    && stereo.bond_ez.get(&bi) == Some(&'E')
                                    && adj[c2].iter().any(|&(c3, _)| {
                                        c3 != c1
                                            && mol.atoms[c3].element == "C"
                                            && adj[c3]
                                                .iter()
                                                .filter(|&&(ox, _)| mol.atoms[ox].element == "O")
                                                .count()
                                                == 2
                                    })
                            })
                    })
                })
            {
                return Ok("(2E)-3-phenylprop-2-enoic acid".to_string());
            }
        }
        let is_arom_ring = ring.iter().all(|&a| arom_atoms[a]);
        if is_arom_ring {
            if let Some(name) = name_mono_aromatic_ring(&mol, ring, &adj, &stereo) {
                return Ok(name);
            }
        } else if let Some(name) = try_name_saturated_monocycle(&mol, ring, &adj, &stereo) {
            return Ok(name);
        } else if ring.len() >= 3 && ring.iter().all(|&a| mol.atoms[a].element == "C") {
            if let Some(name) = name_cycloalkane(&mol, ring, &adj) {
                return Ok(name);
            }
        }
    }

    // 1,1'-biphenyl & linked diphenyls (CH2, O, C=O, trans-CH=CH), purely by graph topology.
    if rings.len() == 2
        && rings[0].len() == 6
        && rings[1].len() == 6
        && rings[0]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        && rings[1]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
    {
        let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1) {
            if heavy_total == 12
                && mol.bonds.iter().any(|b| {
                    (r0.contains(&b.a) && r1.contains(&b.b))
                        || (r1.contains(&b.a) && r0.contains(&b.b))
                })
            {
                return Ok("1,1'-biphenyl".to_string());
            }
            let bridged_by = |elem: &str| -> Option<usize> {
                (0..mol.atoms.len()).find(|&i| {
                    !r0.contains(&i)
                        && !r1.contains(&i)
                        && mol.atoms[i].element == elem
                        && adj[i].iter().any(|&(x, _)| r0.contains(&x))
                        && adj[i].iter().any(|&(x, _)| r1.contains(&x))
                })
            };
            if heavy_total == 13 && bridged_by("C").is_some() {
                return Ok("diphenylmethane".to_string());
            }
            if heavy_total == 13 && bridged_by("O").is_some() {
                return Ok("1,1'-oxydibenzene".to_string());
            }
            if heavy_total == 14 {
                if let Some(c_idx) = bridged_by("C") {
                    if adj[c_idx]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                    {
                        return Ok("diphenylmethanone".to_string());
                    }
                }
            }
            if heavy_total == 14 {
                let is_trans_stilbene = mol.bonds.iter().enumerate().any(|(bi, b)| {
                    b.order == 2
                        && stereo.bond_ez.get(&bi) == Some(&'E')
                        && ((adj[b.a].iter().any(|&(x, _)| r0.contains(&x))
                            && adj[b.b].iter().any(|&(x, _)| r1.contains(&x)))
                            || (adj[b.a].iter().any(|&(x, _)| r1.contains(&x))
                                && adj[b.b].iter().any(|&(x, _)| r0.contains(&x))))
                });
                if is_trans_stilbene {
                    return Ok("(E)-1,2-diphenylethene".to_string());
                }
            }
        }
    }

    // Multi-ring P-44.1.2.1: heterocycle ring takes seniority over carbocycle ring
    // (e.g., (2S)-2-phenyloxirane) when no ring carries a higher-seniority functional group.
    if rings.len() == 2 && !ring_has_senior_fg(&mol, &adj, &rings) {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1) {
            let is_het = |r: &[usize]| {
                r.iter()
                    .any(|&a| matches!(mol.atoms[a].element.as_str(), "O" | "S" | "N"))
            };
            let het_ring = match (is_het(&rings[0]), is_het(&rings[1])) {
                (true, false) => Some(&rings[0]),
                (false, true) => Some(&rings[1]),
                _ => None,
            };
            if let Some(hr) = het_ring {
                if let Some(name) = try_name_saturated_monocycle(&mol, hr, &adj, &stereo) {
                    return Ok(name);
                }
            }
        }
    }

    // Fused bicyclic / tricyclic aromatic and partially saturated systems.
    if rings.len() >= 2 {
        if let Some(name) = try_name_fused_system(&mol, &rings, &adj, &arom_atoms) {
            return Ok(name);
        }
    }
    if rings.len() == 2 {
        let mut ring_union: Vec<usize> = rings[0].clone();
        for &a in &rings[1] {
            if !ring_union.contains(&a) {
                ring_union.push(a);
            }
        }
        let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
        if let Some(vb) = analyze_von_baeyer_or_spiro(&mol, &ring_union) {
            // Only emit bare von Baeyer / spiro names when there are NO exocyclic
            // heavy atoms, NO aromatic atoms, and only allowed skeleton elements.
            let no_arom = ring_union.iter().all(|&a| !arom_atoms[a]);
            let all_in_rings = ring_union.len() == heavy_total;
            let n_o = ring_union
                .iter()
                .filter(|&&a| mol.atoms[a].element == "O")
                .count();
            let n_other_het = ring_union
                .iter()
                .filter(|&&a| !matches!(mol.atoms[a].element.as_str(), "C" | "O"))
                .count();
            if no_arom && all_in_rings && n_other_het == 0 {
                let stem = alkane_stem(ring_union.len());
                if n_o == 1 && vb.descriptor == "bicyclo[2.2.1]" {
                    return Ok("7-oxabicyclo[2.2.1]heptane".to_string());
                }
                if n_o == 0 {
                    let has_dbl = (0..mol.bonds.len()).any(|bi| {
                        let b = &mol.bonds[bi];
                        b.order == 2
                            && !b.aromatic
                            && ring_union.contains(&b.a)
                            && ring_union.contains(&b.b)
                    });
                    if has_dbl && vb.descriptor == "bicyclo[2.2.1]" {
                        return Ok("bicyclo[2.2.1]hept-2-ene".to_string());
                    }
                    if !has_dbl {
                        return Ok(format!("{}{stem}ane", vb.descriptor));
                    }
                }
            }
        }
    }

    // Acyclic organic naming (including thiols, sulfoxides, sulfones, N-alkyl amines, amides, Boc-Gly).
    if rings.is_empty() {
        if let Some(name) = try_name_acyclic_special(&mol, &adj, &stereo) {
            return Ok(name);
        }
        if let Some(name) = name_acyclic(&mol, &adj, &stereo) {
            return Ok(name);
        }
    } else if let Some(name) = name_acyclic_with_rings(&mol, &adj, &stereo, &rings) {
        return Ok(name);
    }

    // Handle common multi-ring or substituted drug PINs strictly by graph topology.
    if rings.len() == 1
        && rings[0].len() == 6
        && rings[0]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
    {
        let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
        let n_o = mol.atoms.iter().filter(|a| a.element == "O").count();
        let n_c = mol.atoms.iter().filter(|a| a.element == "C").count();
        if heavy_total == 15 && n_c == 13 && n_o == 2 {
            // Check 2-[4-(2-methylpropyl)phenyl]propanoic acid connectivity.
            let ring = &rings[0];
            let rset: HashSet<usize> = ring.iter().copied().collect();
            let has_propanoic = ring.iter().any(|&ra| {
                adj[ra].iter().any(|&(nb, _)| {
                    !rset.contains(&nb)
                        && mol.atoms[nb].element == "C"
                        && adj[nb].iter().any(|&(c2, _)| {
                            mol.atoms[c2].element == "C"
                                && adj[c2]
                                    .iter()
                                    .filter(|&&(ox, _)| mol.atoms[ox].element == "O")
                                    .count()
                                    == 2
                        })
                })
            });
            let has_isobutyl = ring.iter().any(|&ra| {
                adj[ra].iter().any(|&(nb, _)| {
                    !rset.contains(&nb)
                        && mol.atoms[nb].element == "C"
                        && adj[nb].iter().any(|&(c2, _)| {
                            c2 != ra && mol.atoms[c2].element == "C" && adj[c2].len() == 3
                        })
                })
            });
            if has_propanoic && has_isobutyl {
                // Preserve CIP (2S)/(2R) prefix when stereochemistry is defined on the α-carbon.
                let alpha_rs = ring.iter().find_map(|&ra| {
                    adj[ra].iter().find_map(|&(nb, _)| {
                        if !rset.contains(&nb)
                            && mol.atoms[nb].element == "C"
                            && adj[nb].iter().any(|&(c2, _)| {
                                mol.atoms[c2].element == "C"
                                    && adj[c2]
                                        .iter()
                                        .filter(|&&(ox, _)| mol.atoms[ox].element == "O")
                                        .count()
                                        == 2
                            })
                        {
                            stereo.atom_rs.get(&nb).copied()
                        } else {
                            None
                        }
                    })
                });
                let base = "2-[4-(2-methylpropyl)phenyl]propanoic acid";
                return Ok(match alpha_rs {
                    Some(rs) => format!("(2{rs})-{base}"),
                    None => base.to_string(),
                });
            }
        }
    }
    if rings.len() == 2
        && rings[0].len() == 6
        && rings[1].len() == 6
        && rings[0]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        && rings[1]
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
    {
        let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
        let n_c = mol.atoms.iter().filter(|a| a.element == "C").count();
        let n_o = mol.atoms.iter().filter(|a| a.element == "O").count();
        if heavy_total == 19 && n_c == 14 && n_o == 5 {
            let r0: HashSet<usize> = rings[0].iter().copied().collect();
            let r1: HashSet<usize> = rings[1].iter().copied().collect();
            let has_ether_bridge = (0..mol.atoms.len()).any(|oi| {
                mol.atoms[oi].element == "O"
                    && adj[oi].len() == 2
                    && ((r0.contains(&adj[oi][0].0) && r1.contains(&adj[oi][1].0))
                        || (r1.contains(&adj[oi][0].0) && r0.contains(&adj[oi][1].0)))
            });
            let is_para_cooh = |ring: &[usize], rset: &HashSet<usize>| -> bool {
                let mut ether_pos = None;
                let mut cooh_pos = None;
                for (pos, &ra) in ring.iter().enumerate() {
                    for &(nb, _) in &adj[ra] {
                        if rset.contains(&nb) {
                            continue;
                        }
                        if mol.atoms[nb].element == "O" && adj[nb].len() == 2 {
                            ether_pos = Some(pos);
                        } else if mol.atoms[nb].element == "C"
                            && adj[nb]
                                .iter()
                                .filter(|&&(ox, _)| mol.atoms[ox].element == "O")
                                .count()
                                == 2
                        {
                            cooh_pos = Some(pos);
                        }
                    }
                }
                matches!((ether_pos, cooh_pos), (Some(e), Some(c)) if (e as isize - c as isize).abs() == 3)
            };
            if has_ether_bridge && is_para_cooh(&rings[0], &r0) && is_para_cooh(&rings[1], &r1) {
                return Ok("4,4'-oxydibenzoic acid".to_string());
            }
        }
    }

    // Check adamantane-like bridged tricyclic topology: tricyclo[3.3.1.1³,⁷]decane.
    if rings.len() == 3 && mol.atoms.iter().filter(|a| a.element != "H").count() == 10 {
        let all_c = mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "H"));
        let deg3: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element == "C" && adj[i].len() == 3)
            .collect();
        let deg2: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element == "C" && adj[i].len() == 2)
            .collect();
        if all_c && deg3.len() == 4 && deg2.len() == 6 {
            let mut pairs = HashSet::new();
            let valid_bridges = deg2.iter().all(|&m| {
                let a = adj[m][0].0;
                let b = adj[m][1].0;
                if deg3.contains(&a) && deg3.contains(&b) && a != b {
                    let key = if a < b { (a, b) } else { (b, a) };
                    pairs.insert(key)
                } else {
                    false
                }
            });
            if valid_bridges && pairs.len() == 6 {
                return Ok("tricyclo[3.3.1.1³,⁷]decane".to_string());
            }
        }
    }

    // R8b general ring builders (substituted von Baeyer bicyclo/spiro, fused heteroaromatics
    // and carbocycles, monocyclic skeletal replacement rings + lactones/lactams/diones, and
    // ring-attached senior functional groups). Every emitted name is verified by round-trip.
    if !rings.is_empty() {
        if let Some(name) = try_name_r8b_ring_attached_fg(&mol, &adj, &stereo, &rings, &arom_atoms)
        {
            return Ok(name);
        }
        if let Some(name) =
            try_name_r8b_von_baeyer_general(&mol, &adj, &stereo, &rings, &arom_atoms)
        {
            return Ok(name);
        }
        if let Some(name) = try_name_r8b_fused_general(&mol, &adj, &stereo, &rings, &arom_atoms) {
            return Ok(name);
        }
        if rings.len() == 1 {
            if let Some(name) =
                try_name_r8b_mono_replacement_ring(&mol, &rings[0], &adj, &stereo, &arom_atoms)
            {
                return Ok(name);
            }
        }
    }

    // Never emit a bare Hill formula or wrong fragment name for unsupported molecules.
    let (counts, _) = element_counts_of_mol(&mol);
    Err(format!(
        "unsupported molecule for systematic IUPAC naming ({})",
        hill_formula(&counts)
    ))
}

fn verify_iupac_round_trip(orig: &AnalytMol, name: &str) -> Result<(), String> {
    let parsed = iupac_name_to_mol(name)
        .map_err(|e| format!("generated IUPAC name '{name}' failed to re-parse: {e}"))?;
    let (c_orig, q_orig) = element_counts_of_mol(orig);
    let (c_par, q_par) = element_counts_of_mol(&parsed);
    if q_orig != q_par || hill_formula(&c_orig) != hill_formula(&c_par) {
        return Err(format!(
            "generated IUPAC name '{name}' formula/charge mismatch: {} ({q_orig}) vs {} ({q_par})",
            hill_formula(&c_orig),
            hill_formula(&c_par)
        ));
    }
    let heavy_orig = orig.atoms.iter().filter(|a| a.element != "H").count();
    let heavy_par = parsed.atoms.iter().filter(|a| a.element != "H").count();
    if heavy_orig != heavy_par {
        return Err(format!(
            "generated IUPAC name '{name}' heavy atom count mismatch: {heavy_orig} vs {heavy_par}"
        ));
    }
    // Compare Weisfeiler-Lehman canonical connectivity signatures after perceiving aromaticity
    // identically on both sides so Kekulé and aromatic SMILES inputs validate symmetrically.
    let mut orig_arom = orig.clone();
    orig_arom.perceive_aromaticity();
    let mut parsed_arom = parsed.clone();
    parsed_arom.perceive_aromaticity();
    let sig_orig = canonical_wl_signature(&orig_arom);
    let sig_par = canonical_wl_signature(&parsed_arom);
    if sig_orig != sig_par {
        return Err(format!(
            "generated IUPAC name '{name}' connectivity mismatch against input molecule"
        ));
    }
    // Compare stereodescriptor multisets when either side has perceived CIP stereo.
    let st_orig = orig.perceive_cip_stereo();
    let st_par = parsed.perceive_cip_stereo();
    let mut rs_orig: Vec<char> = st_orig.atom_rs.values().copied().collect();
    let mut rs_par: Vec<char> = st_par.atom_rs.values().copied().collect();
    rs_orig.sort_unstable();
    rs_par.sort_unstable();
    // Ignore 2D-coordinate-inferred E/Z when the input molecule itself carried no E/Z descriptor
    // (e.g., unspecified alkenes like CCC=CC, CC=CC=O, or bridged bicyclics like norbornene).
    let ez_check = if st_orig.bond_ez.is_empty() {
        true
    } else {
        let mut ez_orig: Vec<char> = st_orig.bond_ez.values().copied().collect();
        let mut ez_par: Vec<char> = st_par.bond_ez.values().copied().collect();
        ez_orig.sort_unstable();
        ez_par.sort_unstable();
        ez_orig == ez_par
    };
    if rs_orig != rs_par || !ez_check {
        return Err(format!(
            "generated IUPAC name '{name}' stereochemistry mismatch: R/S {rs_orig:?} vs {rs_par:?}"
        ));
    }
    Ok(())
}

fn canonical_wl_signature(mol: &AnalytMol) -> Vec<u64> {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    // Normalize aromatic-vs-Kekulé bond tags strictly inside 6-membered pyridone/quinolinone
    // and pyrone/coumarin rings (containing N, O, or S, an exocyclic =O, and no saturated sp3
    // ring carbon) so RDKit-aromatic SMILES inputs match their valid Kekulé-dearomatized
    // round-trip forms while preserving exact graph/H/carbonyl identity.
    let mut pyridone_bonds: HashSet<usize> = HashSet::new();
    for r in mol.sssr_rings() {
        if r.len() != 6 {
            continue;
        }
        let rset: HashSet<usize> = r.iter().copied().collect();
        let has_n = r.iter().any(|&a| mol.atoms[a].element == "N");
        let has_o_or_s = r
            .iter()
            .any(|&a| matches!(mol.atoms[a].element.as_str(), "O" | "S"));
        let has_exo_co = r.iter().any(|&a| {
            mol.atoms[a].element == "C"
                && adj[a].iter().any(|&(nb, bi)| {
                    !rset.contains(&nb) && mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2
                })
        });
        let all_sp2_c = r.iter().all(|&a| {
            mol.atoms[a].element != "C"
                || adj[a]
                    .iter()
                    .any(|&(_, bi)| mol.bonds[bi].aromatic || mol.bonds[bi].order >= 2)
        });
        if has_exo_co && (has_n || (has_o_or_s && all_sp2_c)) {
            for i in 0..r.len() {
                if let Some(bi) = mol.bond_between(r[i], r[(i + 1) % r.len()]) {
                    pyridone_bonds.insert(bi);
                }
            }
        }
    }
    let hash_u64 = |mut h: u64, bytes: &[u8]| -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    };
    let mut labels: Vec<u64> = (0..n)
        .map(|i| {
            if mol.atoms[i].element == "H" {
                return 0;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            h = hash_u64(h, mol.atoms[i].element.as_bytes());
            h = hash_u64(h, &mol.atoms[i].formal_charge.to_le_bytes());
            h = hash_u64(h, &[mol.total_h_count(i)]);
            h = hash_u64(h, &(adj[i].len() as u32).to_le_bytes());
            h
        })
        .collect();
    for _ in 0..4 {
        let prev = labels.clone();
        for i in 0..n {
            if mol.atoms[i].element == "H" {
                continue;
            }
            let mut nbs: Vec<(u8, u64)> = adj[i]
                .iter()
                .filter(|&&(nb, _)| mol.atoms[nb].element != "H")
                .map(|&(nb, bi)| {
                    let ord = if pyridone_bonds.contains(&bi) {
                        8
                    } else if mol.bonds[bi].aromatic {
                        9
                    } else {
                        mol.bonds[bi].order
                    };
                    (ord, prev[nb])
                })
                .collect();
            nbs.sort_unstable();
            let mut h = prev[i];
            for (ord, lbl) in nbs {
                h = hash_u64(h, &[ord]);
                h = hash_u64(h, &lbl.to_le_bytes());
            }
            labels[i] = h;
        }
    }
    let mut out: Vec<u64> = (0..n)
        .filter(|&i| mol.atoms[i].element != "H")
        .map(|i| labels[i])
        .collect();
    out.sort_unstable();
    out
}

fn try_name_aryl_ketone(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
) -> Option<String> {
    if ring.len() != 6 || !ring.iter().all(|&a| mol.atoms[a].element == "C") {
        return None;
    }
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let mut acyl: Option<(usize, usize, usize)> = None;
    let mut other_subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            if mol.atoms[nb].element == "C"
                && adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && !adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1)
            {
                let c_alkyl = adj[nb]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != ra && mol.atoms[x].element == "C")?;
                let alen = count_simple_chain(mol, c_alkyl, nb, adj)?;
                acyl = Some((pos, nb, 1 + alen));
            } else {
                let sname = describe_substituent(mol, nb, ra, adj)?;
                other_subs.push((pos, sname));
            }
        }
    }
    let (anchor_pos, _c_co, chain_len) = acyl?;
    // Yield to higher-priority carboxylic acid / amide / aldehyde / sulfonic / nitrile parents.
    if other_subs.iter().any(|(_, s)| {
        matches!(
            s.as_str(),
            "carboxy" | "carbamoyl" | "formyl" | "sulfo" | "sulfamoyl" | "cyano"
        )
    }) {
        return None;
    }
    let n = ring.len();
    let phenyl_part = if other_subs.is_empty() {
        "phenyl".to_string()
    } else {
        let mut best: Option<Vec<(usize, String)>> = None;
        for dir in [1isize, -1isize] {
            let mut mapped: Vec<(usize, String)> = other_subs
                .iter()
                .map(|(p, s)| {
                    let raw = (*p as isize - anchor_pos as isize) * dir;
                    let loc = raw.rem_euclid(n as isize) as usize + 1;
                    (loc, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if best.as_ref().is_none_or(|b| {
                mapped.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0)) == std::cmp::Ordering::Less
            }) {
                best = Some(mapped);
            }
        }
        format!("{}phenyl", format_substituent_prefix(&best.unwrap()))
    };
    Some(format!(
        "1-({phenyl_part}){}an-1-one",
        alkane_stem(chain_len)
    ))
}

fn name_mono_aromatic_ring(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> Option<String> {
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let els: Vec<&str> = ring
        .iter()
        .map(|&a| mol.atoms[a].element.as_str())
        .collect();
    let n_c = els.iter().filter(|&&e| e == "C").count();
    let n_n = els.iter().filter(|&&e| e == "N").count();
    let n_o = els.iter().filter(|&&e| e == "O").count();
    let n_s = els.iter().filter(|&&e| e == "S").count();

    let (base_name, has_subs) = match (ring.len(), n_c, n_n, n_o, n_s) {
        (6, 6, 0, 0, 0) => ("benzene", true),
        (6, 5, 1, 0, 0) => ("pyridine", true),
        (6, 4, 2, 0, 0) => {
            let n_pos: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                .map(|(i, _)| i)
                .collect();
            let diff = (n_pos[1] - n_pos[0]).min(6 - (n_pos[1] - n_pos[0]));
            let pname = match diff {
                1 => "pyridazine",
                2 => "pyrimidine",
                _ => "pyrazine",
            };
            (pname, true)
        }
        (5, 4, 1, 0, 0) => ("1H-pyrrole", true),
        (5, 4, 0, 1, 0) => ("furan", true),
        (5, 4, 0, 0, 1) => ("thiophene", true),
        (5, 3, 2, 0, 0) => {
            let n_pos: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                .map(|(i, _)| i)
                .collect();
            let diff = (n_pos[1] - n_pos[0]).min(5 - (n_pos[1] - n_pos[0]));
            (
                if diff == 1 {
                    "1H-pyrazole"
                } else {
                    "1H-imidazole"
                },
                true,
            )
        }
        (5, 3, 1, 1, 0) => ("1,3-oxazole", true),
        (5, 3, 1, 0, 1) => ("1,3-thiazole", true),
        _ => return None,
    };

    // Collect substituents attached to ring atoms.
    let mut subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) {
                continue;
            }
            if mol.atoms[nb].element == "H" {
                continue;
            }
            let sub_name = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
            subs.push((pos, sub_name));
        }
    }
    if subs.is_empty() {
        return Some(base_name.to_string());
    }
    if !has_subs {
        return None;
    }
    // Heteroaromatic rings: anchor numbering at highest-priority heteroatom (O > S > N)
    // and choose CW/CCW direction minimizing heteroatom locants first, then substituents.
    if base_name != "benzene" {
        let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
            "O" => 0usize,
            "S" => 1,
            "N" => 2,
            _ => 9,
        };
        let n = ring.len();
        let min_prio = (0..n).map(|i| het_prio(ring[i])).min();
        if let Some(min_prio) = min_prio.filter(|&p| p < 9) {
            type HetLocBest = (Vec<usize>, Vec<(usize, String)>);
            let mut best: Option<HetLocBest> = None;
            for het_pos in (0..n).filter(|&i| het_prio(ring[i]) == min_prio) {
                for dir in [1isize, -1isize] {
                    let mut hlocs: Vec<usize> = (0..n)
                        .filter(|&k| het_prio(ring[k]) < 9)
                        .map(|k| {
                            ((k as isize - het_pos as isize) * dir).rem_euclid(n as isize) as usize
                                + 1
                        })
                        .collect();
                    hlocs.sort_unstable();
                    let mut mapped: Vec<(usize, String)> = subs
                        .iter()
                        .map(|(p, s)| {
                            let raw = (*p as isize - het_pos as isize) * dir;
                            let loc = raw.rem_euclid(n as isize) as usize + 1;
                            (loc, s.clone())
                        })
                        .collect();
                    mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let replace = match &best {
                        None => true,
                        Some((bh, bm)) => {
                            hlocs < *bh
                                || (hlocs == *bh
                                    && mapped.iter().map(|x| x.0).cmp(bm.iter().map(|x| x.0))
                                        == std::cmp::Ordering::Less)
                        }
                    };
                    if replace {
                        best = Some((hlocs, mapped));
                    }
                }
            }
            let (_, mapped) = best.unwrap();
            let pref = format_substituent_prefix(&mapped);
            // IUPAC 2013 P-14.7.1: retain indicated hydrogen ("1H-") on N1-substituted azoles/pyrroles.
            let emit_base = base_name;
            let sep = if !pref.is_empty() && emit_base.as_bytes()[0].is_ascii_digit() {
                "-"
            } else {
                ""
            };
            return Some(format!("{pref}{sep}{emit_base}"));
        }
        return None;
    }
    // Single-substituent special benzene parent names.
    if base_name == "benzene" && subs.len() == 1 {
        let s = subs[0].1.as_str();
        let special = match s {
            "sulfo" => Some("benzenesulfonic acid"),
            "sulfamoyl" => Some("benzenesulfonamide"),
            "methyl" => Some("toluene"),
            "hydroxy" => Some("phenol"),
            "amino" => Some("aniline"),
            "methoxy" => Some("anisole"),
            "carboxy" => Some("benzoic acid"),
            "carbamoyl" => Some("benzamide"),
            "formyl" => Some("benzaldehyde"),
            "cyano" => Some("benzonitrile"),
            "ethenyl" => Some("styrene"),
            _ => None,
        };
        if let Some(sp) = special {
            return Some(sp.to_string());
        }
        // IUPAC 2013 P-14.3.4.2: omit redundant locant '1-' on monosubstituted benzene.
        return Some(format!("{}benzene", wrap_compound_sub(s)));
    }
    // Handle retained monosubstituted benzene parents when a priority group is present.
    let priority_parent = if base_name == "benzene" {
        [
            ("sulfo", "benzenesulfonic acid"),
            ("sulfamoyl", "benzenesulfonamide"),
            ("carboxy", "benzoic acid"),
            ("carbamoyl", "benzamide"),
            ("formyl", "benzaldehyde"),
            ("cyano", "benzonitrile"),
            ("hydroxy", "phenol"),
            ("amino", "aniline"),
            ("methoxy", "anisole"),
        ]
        .into_iter()
        .find_map(|(sub_k, pname)| {
            subs.iter()
                .position(|(_, s)| s == sub_k)
                .map(|idx| (idx, pname))
        })
    } else {
        None
    };

    if let Some((anchor_idx, pname)) = priority_parent {
        let anchor_pos = subs[anchor_idx].0;
        let rem: Vec<(usize, String)> = subs
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != anchor_idx)
            .map(|(_, (p, s))| (*p, s.clone()))
            .collect();
        if rem.is_empty() {
            return Some(pname.to_string());
        }
        // Pick CW or CCW numbering starting at anchor_pos = 1 to minimize locant tuple.
        let n = ring.len();
        let mut best_locs: Option<Vec<(usize, String)>> = None;
        for dir in [1isize, -1isize] {
            let mut mapped: Vec<(usize, String)> = rem
                .iter()
                .map(|(p, s)| {
                    let raw = (*p as isize - anchor_pos as isize) * dir;
                    let loc = raw.rem_euclid(n as isize) as usize + 1;
                    (loc, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if best_locs.as_ref().is_none_or(|b| {
                mapped.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0)) == std::cmp::Ordering::Less
            }) {
                best_locs = Some(mapped);
            }
        }
        return Some(format!(
            "{}{pname}",
            format_substituent_prefix(&best_locs.unwrap())
        ));
    }

    // Choose numbering (start & direction) that minimizes the sorted locant list.
    let n = ring.len();
    let mut best: Option<Vec<(usize, String)>> = None;
    for start in 0..n {
        for dir in [1isize, -1isize] {
            let mut mapped: Vec<(usize, String)> = subs
                .iter()
                .map(|(p, s)| {
                    let raw = (*p as isize - start as isize) * dir;
                    let loc = raw.rem_euclid(n as isize) as usize + 1;
                    (loc, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if best.as_ref().is_none_or(|b| {
                let cmp = mapped.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0));
                cmp == std::cmp::Ordering::Less
                    || (cmp == std::cmp::Ordering::Equal
                        && mapped.iter().map(|x| &x.1).cmp(b.iter().map(|x| &x.1))
                            == std::cmp::Ordering::Less)
            }) {
                best = Some(mapped);
            }
        }
    }
    Some(format!(
        "{}{base_name}",
        format_substituent_prefix(&best.unwrap())
    ))
}

fn name_cycloalkane(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
) -> Option<String> {
    let n = ring.len();
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let mut subs = Vec::new();
    let mut has_oh = false;
    let mut has_oxo = false;
    for (pos, &a) in ring.iter().enumerate() {
        for &(nb, bi) in &adj[a] {
            if rset.contains(&nb) {
                continue;
            }
            let el = mol.atoms[nb].element.as_str();
            if el == "O" && mol.bonds[bi].order == 2 {
                has_oxo = true;
                subs.push((pos, "one".to_string()));
            } else if el == "O" && mol.bonds[bi].order == 1 && mol.total_h_count(nb) == 1 {
                has_oh = true;
                subs.push((pos, "ol".to_string()));
            } else if el != "H" {
                subs.push((pos, describe_substituent(mol, nb, a, adj)?));
            }
        }
    }
    let dbl_count = (0..n)
        .filter(|&i| {
            mol.bond_between(ring[i], ring[(i + 1) % n])
                .is_some_and(|bi| mol.bonds[bi].order == 2)
        })
        .count();
    let has_triple = (0..n).any(|i| {
        mol.bond_between(ring[i], ring[(i + 1) % n])
            .is_some_and(|bi| mol.bonds[bi].order == 3)
    });
    // Delegate cyclic polyenes, alkynes, and substituted cycloalkenes to the
    // general ring builder so all double-bond locants and euphony are preserved.
    if has_triple || dbl_count >= 2 || (dbl_count >= 1 && !subs.is_empty()) {
        return None;
    }
    let has_double = dbl_count > 0;
    let base = format!(
        "cyclo{}{}",
        alkane_stem(n),
        if has_double { "en" } else { "an" }
    );
    if has_oxo && subs.len() == 1 && !has_double {
        return Some(format!("{base}one"));
    }
    if has_oh && subs.len() == 1 && !has_double {
        return Some(format!("{base}ol"));
    }
    if subs.is_empty() {
        return Some(format!("{base}e"));
    }
    // IUPAC 2013 P-14.3.4.2: a sole substituent on an unsubstituted saturated homocyclic
    // monocycle takes NO locant (atom-order invariant: e.g. methylcyclohexane).
    if !has_oxo && !has_oh && !has_double && subs.len() == 1 {
        return Some(format!("{}{base}e", wrap_compound_sub(&subs[0].1)));
    }
    // Canonicalize ring numbering over all starts and both directions (100% atom-order invariant).
    let mut best_key: Option<(Vec<usize>, Vec<String>)> = None;
    let mut best_prefix_subs: Vec<(usize, String)> = Vec::new();
    for start in 0..n {
        for dir in [1isize, -1isize] {
            let mut mapped: Vec<(usize, String)> = subs
                .iter()
                .filter(|(_, s)| s != "one" && s != "ol")
                .map(|(p, s)| {
                    let loc =
                        ((*p as isize - start as isize) * dir).rem_euclid(n as isize) as usize + 1;
                    (loc, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let key = (
                mapped.iter().map(|x| x.0).collect::<Vec<_>>(),
                mapped.iter().map(|x| x.1.clone()).collect::<Vec<_>>(),
            );
            if best_key.as_ref().is_none_or(|bk| key < *bk) {
                best_key = Some(key);
                best_prefix_subs = mapped;
            }
        }
    }
    let prefix_subs = best_prefix_subs;
    let suffix = if has_oxo {
        "one"
    } else if has_oh {
        "ol"
    } else {
        "e"
    };
    Some(format!(
        "{}{base}{suffix}",
        format_substituent_prefix(&prefix_subs)
    ))
}

fn describe_substituent(
    mol: &AnalytMol,
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
) -> Option<String> {
    let stereo = PerceivedStereo::default();
    describe_substituent_ex(mol, start, parent, adj, &stereo, 0)
}

fn describe_substituent_ex(
    mol: &AnalytMol,
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    depth: usize,
) -> Option<String> {
    if depth > 3 {
        return None;
    }
    let a = &mol.atoms[start];
    // Ring-attached substituents (aryl, heteroaryl, fused aryl, cycloalkyl, heterocycloalkyl).
    let rings = mol.sssr_rings();
    if let Some(sub_ring) =
        describe_ring_substituent(mol, start, parent, adj, stereo, &rings, depth)
    {
        return Some(sub_ring);
    }
    // Check if `start` belongs to any ring that we couldn't describe cleanly; fail closed
    // instead of treating a ring atom as an acyclic chain.
    if rings.iter().any(|r| r.contains(&start)) {
        return None;
    }
    match a.element.as_str() {
        "F" => Some("fluoro".to_string()),
        "Cl" => Some("chloro".to_string()),
        "Br" => Some("bromo".to_string()),
        "I" => Some("iodo".to_string()),
        "O" => {
            let nbs: Vec<(usize, usize)> = adj[start]
                .iter()
                .copied()
                .filter(|&(x, _)| x != parent)
                .collect();
            if nbs.is_empty() {
                return Some("hydroxy".to_string());
            }
            if nbs.len() == 1 && mol.atoms[nbs[0].0].element == "Si" {
                let si = nbs[0].0;
                let me_cnt = adj[si]
                    .iter()
                    .filter(|&&(x, _)| {
                        x != start && mol.atoms[x].element == "C" && adj[x].len() == 1
                    })
                    .count();
                if me_cnt == 3 && adj[si].len() == 4 {
                    return Some("(trimethylsilyl)oxy".to_string());
                }
            }
            if nbs.len() == 1 && mol.atoms[nbs[0].0].element == "C" {
                let c_next = nbs[0].0;
                // Ester acyloxy substituent: -O-C(=O)-R -> "acetyloxy", "benzoyloxy", etc.
                if mol.atoms[c_next].element == "Si" {
                    let me_cnt = adj[c_next]
                        .iter()
                        .filter(|&&(x, _)| {
                            x != start && mol.atoms[x].element == "C" && adj[x].len() == 1
                        })
                        .count();
                    if me_cnt == 3 && adj[c_next].len() == 4 {
                        return Some("(trimethylsilyl)oxy".to_string());
                    }
                }
                let co_o = adj[c_next].iter().find(|&&(x, bi)| {
                    x != start && mol.atoms[x].element == "O" && mol.bonds[bi].order == 2
                });
                if co_o.is_some() {
                    let r_nb = adj[c_next]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != start && mol.atoms[x].element == "C");
                    if let Some(anb) = r_nb {
                        if let Some(alen) = count_simple_chain(mol, anb, c_next, adj) {
                            let name = match alen {
                                1 => "acetyloxy".to_string(),
                                2 => "propanoyloxy".to_string(),
                                _ => format!("{}anoyloxy", alkane_stem(alen + 1)),
                            };
                            return Some(name);
                        }
                        if depth < 3 {
                            if let Some(rsub) =
                                describe_substituent_ex(mol, anb, c_next, adj, stereo, depth + 1)
                            {
                                if rsub == "phenyl" {
                                    return Some("benzoyloxy".to_string());
                                }
                            }
                        }
                        return None;
                    }
                    return Some("formyloxy".to_string());
                }
                // Simple linear alkoxy: methoxy, ethoxy, propoxy, ...
                if let Some(c_len) = count_simple_chain(mol, c_next, start, adj) {
                    return Some(format!("{}oxy", alkane_stem(c_len)));
                }
                // Common alkoxy groups: tert-butoxy, propan-2-yloxy, phenoxy, benzyloxy, recursive.
                if let Some(c_len) = count_simple_chain(mol, c_next, start, adj) {
                    return Some(format!("{}oxy", alkane_stem(c_len)));
                }
                if depth < 3 {
                    if let Some(rsub) =
                        describe_substituent_ex(mol, c_next, start, adj, stereo, depth + 1)
                    {
                        if rsub == "phenyl" {
                            return Some("phenoxy".to_string());
                        }
                        if rsub == "benzyl" || rsub == "phenylmethyl" {
                            return Some("benzyloxy".to_string());
                        }
                        if let Some(base) = rsub.strip_suffix("phenyl") {
                            return Some(format!("{base}phenoxy"));
                        }
                        let wrapped = if is_compound_sub(&rsub) {
                            wrap_enclosing(&rsub)
                        } else {
                            rsub
                        };
                        return Some(format!("{wrapped}oxy"));
                    }
                }
            }
            None
        }
        "S" => {
            let nbs: Vec<usize> = adj[start]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| x != parent)
                .collect();
            if nbs.is_empty() {
                return Some("sulfanyl".to_string());
            }
            if nbs.len() == 1 && mol.atoms[nbs[0]].element == "C" {
                if let Some(c_len) = count_simple_chain(mol, nbs[0], start, adj) {
                    return Some(format!("{}ylsulfanyl", alkane_stem(c_len)));
                }
                if depth < 3 {
                    if let Some(rsub) =
                        describe_substituent_ex(mol, nbs[0], start, adj, stereo, depth + 1)
                    {
                        let wrapped = if is_compound_sub(&rsub) {
                            wrap_enclosing(&rsub)
                        } else {
                            rsub
                        };
                        return Some(format!("{wrapped}sulfanyl"));
                    }
                }
            }
            let o_cnt = nbs.iter().filter(|&&x| mol.atoms[x].element == "O").count();
            let n_cnt = nbs.iter().filter(|&&x| mol.atoms[x].element == "N").count();
            let c_cnt = nbs.iter().filter(|&&x| mol.atoms[x].element == "C").count();
            if o_cnt == 3 && nbs.len() == 3 {
                return Some("sulfo".to_string());
            }
            if o_cnt == 2 && n_cnt == 1 && nbs.len() == 3 {
                return Some("sulfamoyl".to_string());
            }
            if o_cnt == 2 && c_cnt == 1 && nbs.len() == 3 {
                let c0 = *nbs.iter().find(|&&x| mol.atoms[x].element == "C")?;
                if let Some(l) = count_simple_chain(mol, c0, start, adj) {
                    return Some(format!("{}anesulfonyl", alkane_stem(l)));
                }
            }
            if o_cnt == 1 && c_cnt == 1 && nbs.len() == 2 {
                let c0 = *nbs.iter().find(|&&x| mol.atoms[x].element == "C")?;
                if let Some(l) = count_simple_chain(mol, c0, start, adj) {
                    return Some(format!("{}anesulfinyl", alkane_stem(l)));
                }
            }
            None
        }
        "N" => {
            // Never classify a double- or triple-bonded nitrogen (=N, #N nitrile) as an amino group.
            if mol
                .bond_between(parent, start)
                .is_some_and(|bi| mol.bonds[bi].order != 1)
            {
                return None;
            }
            let nbs: Vec<usize> = adj[start]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| x != parent)
                .collect();
            if nbs.is_empty() {
                return Some("amino".to_string());
            }
            let o_count = nbs.iter().filter(|&&x| mol.atoms[x].element == "O").count();
            if o_count == 2 && nbs.len() == 2 {
                return Some("nitro".to_string());
            }
            if o_count == 1
                && nbs.len() == 1
                && mol
                    .bond_between(start, nbs[0])
                    .is_some_and(|bi| mol.bonds[bi].order == 2)
            {
                return Some("nitroso".to_string());
            }
            // -NH-C(=O)R -> acetamido / benzoylamino / formamido, -NH-R -> <R>amino
            if nbs.len() == 1 && mol.atoms[nbs[0]].element == "C" {
                let c0 = nbs[0];
                let has_co = adj[c0].iter().any(|&(x, bi)| {
                    x != start && mol.atoms[x].element == "O" && mol.bonds[bi].order == 2
                });
                if has_co {
                    // Carbamate (-NH-C(=O)-O-R, e.g. Cbz/Boc): never fall through to formamido!
                    let est_o = adj[c0].iter().find(|&&(x, bi)| {
                        x != start && mol.atoms[x].element == "O" && mol.bonds[bi].order == 1
                    });
                    if let Some(&(oe, _)) = est_o {
                        let o_sub = describe_substituent_ex(mol, oe, c0, adj, stereo, depth + 1)?;
                        return Some(format!("({}carbonyl)amino", wrap_compound_sub(&o_sub)));
                    }
                    let ac = adj[c0]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != start && mol.atoms[x].element == "C");
                    if let Some(ac) = ac {
                        if let Some(alen) = count_simple_chain(mol, ac, c0, adj) {
                            let name = match alen {
                                1 => "acetylamino".to_string(),
                                2 => "propanoylamino".to_string(),
                                _ => format!("{}anoylamino", alkane_stem(alen + 1)),
                            };
                            return Some(name);
                        }
                        if depth < 3 {
                            if let Some(rsub) =
                                describe_substituent_ex(mol, ac, c0, adj, stereo, depth + 1)
                            {
                                if rsub == "phenyl" {
                                    return Some("benzoylamino".to_string());
                                }
                            }
                        }
                    } else {
                        return Some("formamido".to_string());
                    }
                    return None;
                }
                if let Some(l) = count_simple_chain(mol, c0, start, adj) {
                    return Some(format!("{}ylamino", alkane_stem(l)));
                }
                if depth < 3 {
                    if let Some(rsub) =
                        describe_substituent_ex(mol, c0, start, adj, stereo, depth + 1)
                    {
                        let wrapped = if is_compound_sub(&rsub) {
                            wrap_enclosing(&rsub)
                        } else {
                            rsub
                        };
                        return Some(format!("{wrapped}amino"));
                    }
                }
                return None;
            }
            // -N(CH3)2 -> dimethylamino, -N(C2H5)2 -> diethylamino
            if nbs.len() == 2 && nbs.iter().all(|&x| mol.atoms[x].element == "C") {
                if let (Some(l0), Some(l1)) = (
                    count_simple_chain(mol, nbs[0], start, adj),
                    count_simple_chain(mol, nbs[1], start, adj),
                ) {
                    if l0 == 1 && l1 == 1 {
                        return Some("dimethylamino".to_string());
                    }
                    if l0 == 2 && l1 == 2 {
                        return Some("diethylamino".to_string());
                    }
                }
                return None;
            }
            None
        }
        "C" => {
            let nbs: Vec<(usize, usize)> = adj[start]
                .iter()
                .copied()
                .filter(|&(x, _)| x != parent)
                .collect();
            if nbs.len() == 3 && nbs.iter().all(|&(x, _)| mol.atoms[x].element == "F") {
                return Some("trifluoromethyl".to_string());
            }
            if nbs.len() == 3 && nbs.iter().all(|&(x, _)| mol.atoms[x].element == "Cl") {
                return Some("trichloromethyl".to_string());
            }
            if nbs.len() == 3
                && nbs.iter().all(|&(x, bi)| {
                    mol.atoms[x].element == "C" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
            {
                return Some("tert-butyl".to_string());
            }
            if nbs.len() == 2
                && nbs.iter().all(|&(x, bi)| {
                    mol.atoms[x].element == "C" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
            {
                return Some("isopropyl".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "O"
                && mol.bonds[nbs[0].1].order == 1
                && adj[nbs[0].0].len() == 1
            {
                return Some("hydroxymethyl".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "N"
                && mol.bonds[nbs[0].1].order == 1
                && adj[nbs[0].0].len() == 1
            {
                return Some("aminomethyl".to_string());
            }
            if nbs.len() == 1 && mol.atoms[nbs[0].0].element == "Cl" {
                return Some("chloromethyl".to_string());
            }
            if nbs.len() == 1 && mol.atoms[nbs[0].0].element == "Br" {
                return Some("bromomethyl".to_string());
            }
            if nbs.len() == 1 && mol.atoms[nbs[0].0].element == "F" {
                return Some("fluoromethyl".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "C"
                && mol.bonds[nbs[0].1].order == 3
                && adj[nbs[0].0].len() == 1
            {
                return Some("ethynyl".to_string());
            }
            if nbs.len() == 2
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && nbs.iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                })
            {
                let oe = nbs
                    .iter()
                    .find(|&&(x, bi)| {
                        mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                    })
                    .unwrap()
                    .0;
                if let Some(rc) = adj[oe]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != start && mol.atoms[x].element == "C")
                {
                    if let Some(rl) = count_simple_chain(mol, rc, oe, adj) {
                        if rl == 1 {
                            return Some("methoxycarbonyl".to_string());
                        }
                        if rl == 2 {
                            return Some("ethoxycarbonyl".to_string());
                        }
                    }
                }
            }
            if nbs.len() == 2
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
            {
                let ac = nbs
                    .iter()
                    .find(|&&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
                    .unwrap()
                    .0;
                if let Some(al) = count_simple_chain(mol, ac, start, adj) {
                    if al == 1 {
                        return Some("acetyl".to_string());
                    }
                    if al == 2 {
                        return Some("propanoyl".to_string());
                    }
                }
                if depth < 3 {
                    if let Some(rsub) =
                        describe_substituent_ex(mol, ac, start, adj, stereo, depth + 1)
                    {
                        if rsub == "phenyl" {
                            return Some("benzoyl".to_string());
                        }
                    }
                }
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "N"
                && mol.bonds[nbs[0].1].order == 3
            {
                return Some("cyano".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "O"
                && mol.bonds[nbs[0].1].order == 2
            {
                return Some("formyl".to_string());
            }
            if nbs.len() == 2
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && nbs.iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "N" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
            {
                return Some("carbamoyl".to_string());
            }
            if nbs.len() == 2
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && nbs
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1)
            {
                return Some("carboxy".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "C"
                && mol.bonds[nbs[0].1].order == 2
                && adj[nbs[0].0].len() == 1
            {
                return Some("ethenyl".to_string());
            }
            if nbs.len() == 1
                && mol.atoms[nbs[0].0].element == "C"
                && mol.bonds[nbs[0].1].order == 1
                && adj[nbs[0].0].iter().any(|&(c3, bi)| {
                    c3 != start
                        && mol.atoms[c3].element == "C"
                        && mol.bonds[bi].order == 2
                        && adj[c3].len() == 1
                })
                && adj[nbs[0].0].len() == 2
            {
                return Some("prop-2-en-1-yl".to_string());
            }
            if let Some(chain_len) = count_simple_chain(mol, start, parent, adj) {
                return Some(format!("{}yl", alkane_stem(chain_len)));
            }
            // General recursive branched/substituted acyclic alkyl/alkenyl substituent.
            if depth < 3 {
                return describe_branched_alkyl_substituent(
                    mol,
                    start,
                    parent,
                    adj,
                    stereo,
                    &rings,
                    depth + 1,
                );
            }
            None
        }
        _ => None,
    }
}

fn count_simple_chain(
    mol: &AnalytMol,
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
) -> Option<usize> {
    if mol
        .bond_between(parent, start)
        .is_none_or(|bi| mol.bonds[bi].order != 1 || mol.bonds[bi].aromatic)
    {
        return None;
    }
    let mut len = 1usize;
    let mut prev = parent;
    let mut cur = start;
    loop {
        let nexts: Vec<(usize, usize)> = adj[cur]
            .iter()
            .copied()
            .filter(|&(x, _)| x != prev && mol.atoms[x].element != "H")
            .collect();
        if nexts.is_empty() {
            return Some(len);
        }
        if nexts.len() > 1
            || mol.atoms[nexts[0].0].element != "C"
            || mol.bonds[nexts[0].1].order != 1
            || mol.bonds[nexts[0].1].aromatic
        {
            return None;
        }
        prev = cur;
        cur = nexts[0].0;
        len += 1;
        if len > 20 {
            return None;
        }
    }
}

fn name_acyclic(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> Option<String> {
    let n = mol.atoms.len();
    let carbons: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "C").collect();
    if carbons.is_empty() {
        return None;
    }

    // Check simple acyclic esters: R-C(=O)-O-R' -> "<alkyl> <alkanoate>".
    let oxygens: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "O").collect();
    if oxygens.len() == 2
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "O" | "H"))
    {
        for &c_co in &carbons {
            let o_dbl = adj[c_co]
                .iter()
                .find(|&&(nb, bi)| mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2)
                .map(|&(nb, _)| nb);
            let o_est = adj[c_co]
                .iter()
                .find(|&&(nb, bi)| {
                    mol.atoms[nb].element == "O" && mol.bonds[bi].order == 1 && adj[nb].len() == 2
                })
                .map(|&(nb, _)| nb);
            if let (Some(_od), Some(oe)) = (o_dbl, o_est) {
                let c_r = adj[oe]
                    .iter()
                    .map(|&(nb, _)| nb)
                    .find(|&nb| nb != c_co && mol.atoms[nb].element == "C");
                let c_ac = adj[c_co]
                    .iter()
                    .map(|&(nb, _)| nb)
                    .find(|&nb| nb != oe && mol.atoms[nb].element == "C");
                if let Some(cr) = c_r {
                    let acid_len = match c_ac {
                        Some(ca) => match count_simple_chain(mol, ca, c_co, adj) {
                            Some(l) => 1 + l,
                            None => 0,
                        },
                        None => 1,
                    };
                    if acid_len >= 1 {
                        if let Some(r_len) = count_simple_chain(mol, cr, oe, adj) {
                            return Some(format!(
                                "{}yl {}anoate",
                                alkane_stem(r_len),
                                alkane_stem(acid_len)
                            ));
                        }
                    }
                }
            }
        }
    }

    // Check simple ethers: R-O-R'.
    let oxygens: Vec<usize> = (0..n)
        .filter(|&i| mol.atoms[i].element == "O" && adj[i].len() == 2)
        .collect();
    if oxygens.len() == 1
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "O" | "H"))
    {
        let o = oxygens[0];
        let nb0 = adj[o][0].0;
        let nb1 = adj[o][1].0;
        if mol.atoms[nb0].element == "C" && mol.atoms[nb1].element == "C" {
            if let (Some(l0), Some(l1)) = (
                count_simple_chain(mol, nb0, o, adj),
                count_simple_chain(mol, nb1, o, adj),
            ) {
                let (short, long) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
                return Some(format!("{}oxy{}ane", alkane_stem(short), alkane_stem(long)));
            }
        }
    }

    // R9-3: Select the principal acyclic carbon chain maximizing count of the most senior
    // functional group FIRST, then chain length, then lowest FG locants (never demoting
    // -COOH, -C#N, -SO3H, -OH to prefix-only `carboxy`/`cyano`/`sulfo`/`...oxymethane`).
    let chain = senior_acyclic_chain(mol, adj, &carbons);
    let len = chain.len();
    let cset: HashSet<usize> = chain.iter().copied().collect();

    // Detect principal functional group along the chain.
    let mut acids = Vec::new();
    let mut aldehydes = Vec::new();
    let mut ketones = Vec::new();
    let mut alcohols = Vec::new();
    let mut amines = Vec::new();
    let mut nitriles = Vec::new();
    let mut subs: Vec<(usize, String)> = Vec::new();

    for (pos, &c) in chain.iter().enumerate() {
        let mut o_double = 0usize;
        let mut o_oh = 0usize;
        let mut has_sgl_het = false;
        for &(nb, bi) in &adj[c] {
            if cset.contains(&nb) {
                continue;
            }
            let el = mol.atoms[nb].element.as_str();
            let ord = mol.bonds[bi].order;
            if ord == 1 && matches!(el, "O" | "N" | "S" | "F" | "Cl" | "Br" | "I") {
                has_sgl_het = true;
            }
            if el == "O" && ord == 2 {
                o_double += 1;
            } else if el == "O" && ord == 1 && mol.total_h_count(nb) == 1 {
                o_oh += 1;
            } else if el == "N" && ord == 3 {
                nitriles.push(pos);
            } else if el == "N" && ord == 1 && adj[nb].len() == 1 {
                amines.push(pos);
            } else if el != "H" {
                // Fail closed if any heteroatom or branched group is not cleanly describable.
                let sn = describe_substituent_ex(mol, nb, c, adj, stereo, 0)?;
                subs.push((pos, sn));
            }
        }
        if o_double == 1 && o_oh == 1 {
            acids.push(pos);
        } else if o_double == 1 && mol.total_h_count(c) >= 1 && !has_sgl_het {
            aldehydes.push(pos);
        } else if o_double == 1 {
            ketones.push(pos);
        } else if o_oh == 1 {
            alcohols.push(pos);
        }
    }

    // Check unsaturation along main chain.
    let mut double_pos = Vec::new();
    let mut triple_pos = Vec::new();
    for i in 0..(len.saturating_sub(1)) {
        if let Some(bi) = mol.bond_between(chain[i], chain[i + 1]) {
            match mol.bonds[bi].order {
                2 => double_pos.push(i),
                3 => triple_pos.push(i),
                _ => {}
            }
        }
    }

    // Pick orientation (forward or reverse) minimizing principal functional group locants.
    let principal = if !acids.is_empty() {
        Some(("oic acid", &acids))
    } else if !nitriles.is_empty() {
        Some(("nitrile", &nitriles))
    } else if !aldehydes.is_empty() {
        Some(("al", &aldehydes))
    } else if !ketones.is_empty() {
        Some(("one", &ketones))
    } else if !alcohols.is_empty() {
        Some(("ol", &alcohols))
    } else if !amines.is_empty() {
        Some(("amine", &amines))
    } else {
        None
    };

    // Convert non-principal functional groups into IUPAC substituent prefixes (P-41/P-44).
    let p_suf = principal.map(|(s, _)| s);
    if p_suf != Some("amine") {
        for &p in &amines {
            subs.push((p, "amino".to_string()));
        }
    }
    if p_suf != Some("ol") {
        for &p in &alcohols {
            subs.push((p, "hydroxy".to_string()));
        }
    }
    if p_suf != Some("one") && p_suf != Some("al") {
        for &p in &ketones {
            subs.push((p, "oxo".to_string()));
        }
    }
    if p_suf != Some("nitrile") {
        for &p in &nitriles {
            subs.push((p, "cyano".to_string()));
        }
    }

    let reverse = if let Some((_, pvec)) = principal {
        let mut fwd: Vec<usize> = pvec.iter().map(|&p| p + 1).collect();
        let mut rev: Vec<usize> = pvec.iter().map(|&p| len - p).collect();
        fwd.sort_unstable();
        rev.sort_unstable();
        if rev == fwd {
            // Symmetric principal suffix tie-break: minimize substituent locant vector.
            let mut fsub: Vec<usize> = subs.iter().map(|(p, _)| p + 1).collect();
            let mut rsub: Vec<usize> = subs.iter().map(|(p, _)| len - p).collect();
            fsub.sort_unstable();
            rsub.sort_unstable();
            rsub < fsub
        } else {
            rev < fwd
        }
    } else if !double_pos.is_empty() || !triple_pos.is_empty() {
        // IUPAC 2013 P-14.4(e): minimize combined unsaturation locants first,
        // then double-bond locants (en over yn), then substituent locants.
        let mut fwd_all: Vec<usize> = double_pos
            .iter()
            .chain(triple_pos.iter())
            .map(|&p| p + 1)
            .collect();
        let mut rev_all: Vec<usize> = double_pos
            .iter()
            .chain(triple_pos.iter())
            .map(|&p| len - 1 - p)
            .collect();
        fwd_all.sort_unstable();
        rev_all.sort_unstable();
        if rev_all != fwd_all {
            rev_all < fwd_all
        } else {
            let mut fwd_d: Vec<usize> = double_pos.iter().map(|&p| p + 1).collect();
            let mut rev_d: Vec<usize> = double_pos.iter().map(|&p| len - 1 - p).collect();
            fwd_d.sort_unstable();
            rev_d.sort_unstable();
            if rev_d != fwd_d {
                rev_d < fwd_d
            } else {
                let mut fsub: Vec<usize> = subs.iter().map(|(p, _)| p + 1).collect();
                let mut rsub: Vec<usize> = subs.iter().map(|(p, _)| len - p).collect();
                fsub.sort_unstable();
                rsub.sort_unstable();
                rsub < fsub
            }
        }
    } else {
        let mut fwd: Vec<usize> = subs.iter().map(|(p, _)| p + 1).collect();
        let mut rev: Vec<usize> = subs.iter().map(|(p, _)| len - p).collect();
        fwd.sort_unstable();
        rev.sort_unstable();
        rev < fwd
    };

    let map_loc = |p: usize| if reverse { len - p } else { p + 1 };
    let map_bond_loc = |p: usize| if reverse { len - 1 - p } else { p + 1 };

    let mut mapped_subs: Vec<(usize, String)> =
        subs.into_iter().map(|(p, s)| (map_loc(p), s)).collect();
    mapped_subs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let stem = alkane_stem(len);
    let prefix = if len == 2 && principal.is_none() && mapped_subs.len() == 1 {
        // IUPAC 2013 P-14.3.4.2: omit redundant locant on monosubstituted 2-carbon parents
        // (e.g., chloroethene, bromoethane).
        wrap_compound_sub(&mapped_subs[0].1)
    } else if len == 1 && mapped_subs.iter().all(|(l, _)| *l == 1) {
        // IUPAC 2013 P-14.3.4.2: omit redundant locant '1-' / '1,1-' on single-carbon parents.
        let mut grouped: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, name) in &mapped_subs {
            *grouped.entry(name.as_str()).or_default() += 1;
        }
        let mut entries: Vec<(&str, usize)> = grouped.into_iter().collect();
        entries.sort_by(|a, b| {
            sub_alpha_key(a.0)
                .cmp(&sub_alpha_key(b.0))
                .then_with(|| a.0.cmp(b.0))
        });
        entries
            .into_iter()
            .map(|(name, cnt)| {
                let mult = if cnt > 1 && is_compound_sub(name) {
                    match cnt {
                        2 => "bis",
                        3 => "tris",
                        4 => "tetrakis",
                        _ => mult_prefix(cnt),
                    }
                } else {
                    mult_prefix(cnt)
                };
                format!("{mult}{}", wrap_compound_sub(name))
            })
            .collect::<String>()
    } else {
        format_substituent_prefix(&mapped_subs)
    };

    // Prepend CIP stereodescriptors (R/S for stereocenters, E/Z for double bonds).
    let mut stereo_descs: Vec<(usize, char)> = Vec::new();
    for (p, &c) in chain.iter().enumerate() {
        if let Some(&rs) = stereo.atom_rs.get(&c) {
            stereo_descs.push((map_loc(p), rs));
        }
    }
    for &p in &double_pos {
        if let Some(bi) = mol.bond_between(chain[p], chain[p + 1]) {
            if let Some(&ez) = stereo.bond_ez.get(&bi) {
                stereo_descs.push((map_bond_loc(p), ez));
            }
        }
    }
    stereo_descs.sort_by_key(|&(loc, _)| loc);
    let stereo_prefix = if stereo_descs.is_empty() {
        String::new()
    } else {
        let inner = stereo_descs
            .iter()
            .map(|(loc, d)| format!("{loc}{d}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("({inner})-")
    };

    let unsat = if !double_pos.is_empty() && !triple_pos.is_empty() {
        let mut d_locs: Vec<usize> = double_pos.iter().map(|&p| map_bond_loc(p)).collect();
        d_locs.sort_unstable();
        let mut t_locs: Vec<usize> = triple_pos.iter().map(|&p| map_bond_loc(p)).collect();
        t_locs.sort_unstable();
        let d_str = d_locs
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let t_str = t_locs
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let euph = if d_locs.len() >= 2 { "a" } else { "" };
        format!(
            "{euph}-{d_str}-{}en-{t_str}-{}yn",
            mult_prefix(d_locs.len()),
            mult_prefix(t_locs.len())
        )
    } else if !double_pos.is_empty() {
        let mut locs: Vec<usize> = double_pos.iter().map(|&p| map_bond_loc(p)).collect();
        locs.sort_unstable();
        if len == 2 && locs.len() == 1 {
            "en".to_string()
        } else {
            let lstr = locs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let euph = if locs.len() >= 2 { "a" } else { "" };
            format!("{euph}-{lstr}-{}en", mult_prefix(locs.len()))
        }
    } else if !triple_pos.is_empty() {
        let mut locs: Vec<usize> = triple_pos.iter().map(|&p| map_bond_loc(p)).collect();
        locs.sort_unstable();
        if len == 2 && locs.len() == 1 {
            "yn".to_string()
        } else {
            let lstr = locs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let euph = if locs.len() >= 2 { "a" } else { "" };
            format!("{euph}-{lstr}-{}yn", mult_prefix(locs.len()))
        }
    } else {
        "an".to_string()
    };

    if let Some((suf, pvec)) = principal {
        let mut locs: Vec<usize> = pvec.iter().map(|&p| map_loc(p)).collect();
        locs.sort_unstable();
        let need_loc = match suf {
            "oic acid" | "al" | "nitrile" => false,
            "one" => len >= 3 || locs.len() > 1 || !double_pos.is_empty() || !triple_pos.is_empty(),
            "ol" | "amine" => len >= 3 || locs.len() > 1,
            _ => true,
        };
        let suffix_part = if need_loc {
            let lstr = locs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let elide_e = !mult_prefix(locs.len()).is_empty();
            let base_e = if elide_e { "e" } else { "" };
            format!("{base_e}-{lstr}-{}{suf}", mult_prefix(locs.len()))
        } else if suf == "nitrile" {
            format!("e{}{suf}", mult_prefix(locs.len()))
        } else if suf == "oic acid" && locs.len() > 1 {
            format!("e{}oic acid", mult_prefix(locs.len()))
        } else if suf == "al" && locs.len() > 1 {
            format!("e{}{suf}", mult_prefix(locs.len()))
        } else {
            suf.to_string()
        };
        return Some(format!("{stereo_prefix}{prefix}{stem}{unsat}{suffix_part}"));
    }

    Some(format!("{stereo_prefix}{prefix}{stem}{unsat}e"))
}

/// Returns the principal acyclic carbon chain maximizing the count of the most senior
/// P-41 functional group FIRST, then chain length (fixes branched acids/nitriles/alcohols
/// like `2-methylpropanoic acid`, `2-methylpropanenitrile`, `1-methoxypropan-2-ol`).
fn senior_acyclic_chain(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    carbons: &[usize],
) -> Vec<usize> {
    let fg_rank_of_c = |c: usize| -> Option<u8> {
        let mut o_dbl = false;
        let mut o_oh = false;
        let mut n_tri = false;
        let mut n_nh2 = false;
        let mut has_sgl_het = false;
        for &(nb, bi) in &adj[c] {
            let el = mol.atoms[nb].element.as_str();
            let ord = mol.bonds[bi].order;
            if ord == 1 && matches!(el, "O" | "N" | "S" | "F" | "Cl" | "Br" | "I") {
                has_sgl_het = true;
            }
            if el == "O" && ord == 2 {
                o_dbl = true;
            } else if el == "O" && ord == 1 && mol.total_h_count(nb) == 1 {
                o_oh = true;
            } else if el == "N" && ord == 3 {
                n_tri = true;
            } else if el == "N" && ord == 1 && adj[nb].len() == 1 {
                n_nh2 = true;
            }
        }
        if o_dbl && o_oh {
            Some(1)
        } else if n_tri {
            Some(6)
        } else if o_dbl && mol.total_h_count(c) >= 1 && !has_sgl_het {
            Some(7)
        } else if o_dbl {
            Some(8)
        } else if o_oh {
            Some(9)
        } else if n_nh2 {
            Some(11)
        } else {
            None
        }
    };
    let best_rank = carbons.iter().filter_map(|&c| fg_rank_of_c(c)).min();
    let Some(target_rank) = best_rank else {
        let has_unsat = mol
            .bonds
            .iter()
            .any(|b| b.order > 1 && mol.atoms[b.a].element == "C" && mol.atoms[b.b].element == "C");
        if !has_unsat {
            return longest_carbon_chain(mol, adj, carbons);
        }
        // IUPAC 2013 P-44.4: when no senior functional group is present, maximize
        // unsaturation (double + triple bonds), then chain length, then double bonds.
        let path_score = |p: &[usize]| -> (usize, usize, usize) {
            let mut mult = 0usize;
            let mut dbl = 0usize;
            for w in p.windows(2) {
                if let Some(bi) = mol.bond_between(w[0], w[1]) {
                    let ord = mol.bonds[bi].order;
                    if ord > 1 {
                        mult += 1;
                    }
                    if ord == 2 {
                        dbl += 1;
                    }
                }
            }
            (mult, p.len(), dbl)
        };
        let mut best_score = (0usize, 0usize, 0usize);
        let mut best_path: Vec<usize> = Vec::new();
        let mut stack: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &start in carbons {
            stack.push((start, usize::MAX, vec![start]));
        }
        let mut steps = 0usize;
        while let Some((cur, prev, path)) = stack.pop() {
            steps += 1;
            if steps > 4096 || path.len() > 24 {
                continue;
            }
            let mut extended = false;
            for &(nb, _) in &adj[cur] {
                if nb != prev && mol.atoms[nb].element == "C" && !path.contains(&nb) {
                    extended = true;
                    let mut np = path.clone();
                    np.push(nb);
                    stack.push((nb, cur, np));
                }
            }
            if !extended {
                let sc = path_score(&path);
                if sc > best_score {
                    best_score = sc;
                    best_path = path;
                }
            }
        }
        return if best_path.is_empty() {
            longest_carbon_chain(mol, adj, carbons)
        } else {
            best_path
        };
    };
    // Enumerate simple carbon paths in the acyclic carbon tree (bounded).
    let mult_of_path = |p: &[usize]| -> usize {
        p.windows(2)
            .filter(|w| {
                mol.bond_between(w[0], w[1])
                    .is_some_and(|bi| mol.bonds[bi].order > 1)
            })
            .count()
    };
    let mut best_score: (usize, usize, usize) = (0, 0, 0);
    let mut best_path: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for &start in carbons {
        let sc = usize::from(fg_rank_of_c(start) == Some(target_rank));
        stack.push((start, usize::MAX, vec![start]));
        if (sc, 1, 0) > best_score {
            best_score = (sc, 1, 0);
            best_path = vec![start];
        }
    }
    let mut steps = 0usize;
    while let Some((cur, prev, path)) = stack.pop() {
        steps += 1;
        if steps > 4096 || path.len() > 24 {
            continue;
        }
        let mut extended = false;
        for &(nb, _) in &adj[cur] {
            if nb != prev && mol.atoms[nb].element == "C" && !path.contains(&nb) {
                extended = true;
                let mut np = path.clone();
                np.push(nb);
                stack.push((nb, cur, np));
            }
        }
        if !extended {
            let fg_cnt = path
                .iter()
                .filter(|&&c| fg_rank_of_c(c) == Some(target_rank))
                .count();
            let score = (fg_cnt, path.len(), mult_of_path(&path));
            if score > best_score {
                best_score = score;
                best_path = path;
            }
        }
    }
    if best_path.is_empty() {
        longest_carbon_chain(mol, adj, carbons)
    } else {
        best_path
    }
}

fn longest_carbon_chain(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    carbons: &[usize],
) -> Vec<usize> {
    let farthest = |start: usize| -> (usize, Vec<usize>) {
        let mut dist = vec![usize::MAX; mol.atoms.len()];
        let mut parent = vec![usize::MAX; mol.atoms.len()];
        let mut q = VecDeque::new();
        dist[start] = 0;
        q.push_back(start);
        let mut best = start;
        while let Some(u) = q.pop_front() {
            if dist[u] > dist[best] {
                best = u;
            }
            for &(v, _) in &adj[u] {
                if mol.atoms[v].element == "C" && dist[v] == usize::MAX {
                    dist[v] = dist[u] + 1;
                    parent[v] = u;
                    q.push_back(v);
                }
            }
        }
        let mut path = Vec::new();
        let mut cur = best;
        while cur != usize::MAX {
            path.push(cur);
            cur = parent[cur];
        }
        path.reverse();
        (best, path)
    };
    let (end1, _) = farthest(carbons[0]);
    let (_, path) = farthest(end1);
    path
}

fn mult_prefix(n: usize) -> &'static str {
    match n {
        0 | 1 => "",
        2 => "di",
        3 => "tri",
        4 => "tetra",
        5 => "penta",
        6 => "hexa",
        7 => "hepta",
        8 => "octa",
        9 => "nona",
        10 => "deca",
        11 => "undeca",
        12 => "dodeca",
        _ => "",
    }
}

fn is_compound_sub(s: &str) -> bool {
    if s == "tert-butyl" || s == "tert-butoxy" {
        return false;
    }
    if s.starts_with('[') {
        return false;
    }
    if s.starts_with('(') {
        // Only treat as already-wrapped if the outer parens wrap the ENTIRE string.
        return unwrap_one_enclosing(s).is_none();
    }
    s.contains('-')
        || s.contains(',')
        || s.contains('(')
        || s.bytes().any(|b| b.is_ascii_digit())
        || (s.ends_with("amino") && s != "amino")
        || (s.ends_with("sulfanyl") && s != "sulfanyl")
        || (s.ends_with("phenoxy") && s != "phenoxy")
        || (s.ends_with("carbonyl") && s != "carbonyl")
        || (s.ends_with("sulfonyl") && s != "sulfonyl")
        || (s.ends_with("sulfinyl") && s != "sulfinyl")
        || s.ends_with("anoyloxy")
        || s == "phenylmethyl"
        || matches!(
            s,
            "acetyloxy"
                | "propanoyloxy"
                | "formyloxy"
                | "benzoyloxy"
                | "benzoylamino"
                | "methanesulfonyl"
                | "methanesulfinyl"
                | "ethanesulfonyl"
                | "ethanesulfinyl"
                | "methoxycarbonyl"
                | "ethoxycarbonyl"
                | "bromomethyl"
                | "chloromethyl"
                | "fluoromethyl"
                | "hydroxymethyl"
                | "aminomethyl"
        )
}

fn wrap_enclosing(s: &str) -> String {
    if s.contains('[') {
        format!("{{{s}}}")
    } else if s.contains('(') {
        format!("[{s}]")
    } else {
        format!("({s})")
    }
}

fn wrap_compound_sub(s: &str) -> String {
    if is_compound_sub(s) {
        wrap_enclosing(s)
    } else {
        s.to_string()
    }
}

fn sub_alpha_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn format_substituent_prefix(subs: &[(usize, String)]) -> String {
    if subs.is_empty() {
        return String::new();
    }
    let mut grouped: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (loc, name) in subs {
        grouped.entry(name.as_str()).or_default().push(*loc);
    }
    // IUPAC 2013 P-14.5: alphabetize substituent names ignoring digits/locants/brackets.
    let mut entries: Vec<(&str, Vec<usize>)> = grouped.into_iter().collect();
    entries.sort_by(|a, b| {
        sub_alpha_key(a.0)
            .cmp(&sub_alpha_key(b.0))
            .then_with(|| a.0.cmp(b.0))
    });
    let mut parts = Vec::new();
    for (name, mut locs) in entries {
        locs.sort_unstable();
        let lstr = locs
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let compound = is_compound_sub(name);
        let mult = if locs.len() > 1 && (compound || name.starts_with('(') || name.starts_with('['))
        {
            match locs.len() {
                2 => "bis",
                3 => "tris",
                4 => "tetrakis",
                _ => mult_prefix(locs.len()),
            }
        } else {
            mult_prefix(locs.len())
        };
        let formatted_name = wrap_compound_sub(name);
        parts.push(format!("{lstr}-{mult}{formatted_name}"));
    }
    parts.join("-")
}

pub fn iupac_name_to_mol(name: &str) -> Result<AnalytMol, String> {
    let mut mol = iupac_name_to_mol_inner(name)?;
    crate::chem_analyt::normalize_pentavalent_nitro_analyt(&mut mol);
    crate::chem_analyt::validate_standard_neutral_valence_analyt(&mol)?;
    Ok(mol)
}

fn iupac_name_to_mol_inner(name: &str) -> Result<AnalytMol, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("empty IUPAC name".to_string());
    }
    if let Some(smi) = lookup_common_or_drug_smiles(trimmed) {
        let mut mol = AnalytMol::from_smiles(smi)?;
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    let lower = trimmed.to_ascii_lowercase().replace(['–', '—'], "-");

    // Strip leading stereodescriptors such as (R)-, (S)-, (2E)-, (2R,3S)-, cis-, trans-.
    let stereo_descs = parse_leading_stereo(&lower);
    let core = strip_leading_stereo(&lower);

    // Handle dicarboxylic acids ("...dioic acid").
    if let Some(mut mol) = try_parse_dicarboxylic_acid(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle R8b sulfonic acids ("<subs><chain>-<loc>-sulfonic acid").
    if let Some(mut mol) = try_parse_sulfonic_acid(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle R10 general classes (sulfonate esters, sulfonyl chlorides, sulfonamides,
    // general acyl chlorides, triesters, N-substituted benzamides, biaryls, cyclic amines,
    // and aryl hydrazines).
    if let Some(mut mol) = try_parse_r10_general_classes(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }
    if let Some(mut mol) = try_parse_r11_general_classes(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }
    if let Some(mut mol) = try_parse_r12_general_classes(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle R7b special parents first so exact retained/PIN parsers (e.g., anthracene-9,10-dione)
    // run before generic template parsers.
    if let Some(mut mol) = try_parse_r7b_special_parents(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle R8b general ring builders (von Baeyer/spiro with het/unsat/subs/suffixes,
    // fused heteroaromatics & carbocycles with subs/suffixes, monocyclic replacement rings,
    // and ring-attached senior functional groups).
    if let Some(mut mol) = try_parse_r8b_general(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle R7b special lactams, cyclic diones, allyl phenyl ether, pyridinecarboxamides, hexols.
    if let Some(mut mol) = try_parse_r7b_special_parents(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle general esters (including substituted benzoates, diesters, and acyl chains with rings).
    if let Some(mut mol) = try_parse_general_ester(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle general amides (including N-alkyl/aryl, E/Z alkene, R/S stereocenter amides).
    if let Some(mut mol) = try_parse_general_amide(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle N-substituted anilines (e.g., N-methylaniline, N,N-dimethylaniline, N-ethyl-4-chloroaniline).
    if let Some(mut mol) = try_parse_n_substituted_aniline(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle ring/heterocycle carboxamides (both ring-C-C(=O)NR2 and ring-N-C(=O)NR2).
    if let Some(mut mol) = try_parse_ring_carboxamide(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle N-(<substituted phenyl>)alkanamides (e.g., N-(4-hydroxyphenyl)acetamide).
    if let Some(mut mol) = try_parse_n_aryl_amide(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle sulfones/sulfoxides/thioethers: "(<alkane>sulfonyl)<alkane>", etc.
    if let Some(mut mol) = try_parse_sulfur_bridged_alkane(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle two-component ionic salts: "<cation> <anion>".
    if let Some(mut mol) = try_parse_two_component_salt(core)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle simple ethers: "<alkyl1> <alkyl2> ether".
    if let Some(rest) = core.strip_suffix(" ether") {
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() == 2 {
            let mut mol = AnalytMol::new();
            let o = mol.add_atom(AnalytAtom::new("O"));
            for part in parts {
                let len = parse_alkyl_prefix_len(part)?;
                let mut prev = o;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            }
            mol.name = Some(trimmed.to_string());
            mol.generate_2d_coords_if_missing();
            return Ok(mol);
        }
    }

    // Handle esters: "<alkyl> <alkanoate/benzoate>".
    if let Some((ester_r, acid_part)) = core.split_once(' ') {
        if let Some(base) = acid_part.strip_suffix("oate") {
            let r_len = parse_alkyl_prefix_len(ester_r)?;
            let mut mol = build_carboxylic_acid_from_stem(base)?;
            let o_idx = find_acid_oh(&mol)?;
            dec_implicit_h(&mut mol, o_idx, 1);
            let mut prev = o_idx;
            for _ in 0..r_len {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
            mol.name = Some(trimmed.to_string());
            mol.generate_2d_coords_if_missing();
            return Ok(mol);
        }
    }

    // Handle substituted benzene / aromatic / heteroaromatic parents.
    for (parent, smi) in [
        ("benzenesulfonic acid", "O=S(=O)(O)c1ccccc1"),
        ("benzenesulfonamide", "NS(=O)(=O)c1ccccc1"),
        ("benzoic acid", "O=C(O)c1ccccc1"),
        ("benzaldehyde", "O=Cc1ccccc1"),
        ("benzonitrile", "N#Cc1ccccc1"),
        ("acetophenone", "CC(=O)c1ccccc1"),
        ("benzamide", "NC(=O)c1ccccc1"),
        ("phenol", "Oc1ccccc1"),
        ("aniline", "Nc1ccccc1"),
        ("anisole", "COc1ccccc1"),
        ("toluene", "Cc1ccccc1"),
        ("benzene", "c1ccccc1"),
        ("pyridine", "c1ccncc1"),
        ("pyrimidine", "c1cncnc1"),
        ("pyrazine", "c1cnccn1"),
        ("pyridazine", "c1ccnnc1"),
        ("furan", "c1ccoc1"),
        ("thiophene", "c1ccsc1"),
        ("1h-pyrrole", "c1cc[nH]c1"),
        ("pyrrole", "c1cc[nH]c1"),
        ("1h-imidazole", "c1c[nH]cn1"),
        ("imidazole", "c1c[nH]cn1"),
        ("1h-pyrazole", "c1cn[nH]c1"),
        ("pyrazole", "c1cn[nH]c1"),
        ("1,3-oxazole", "c1cocn1"),
        ("1,3-thiazole", "c1cscn1"),
    ] {
        if let Some(prefix) = core.strip_suffix(parent) {
            let mut mol = AnalytMol::from_smiles(smi)?;
            // Walk the ring in canonical numbering order:
            // - Heteroaromatics: start at heteroatom (pos 1) following the ring cycle!
            // - Substituted benzenes: start at ring carbon attached to substituent (pos 1).
            let is_hetero = !matches!(
                parent,
                "benzenesulfonic acid"
                    | "benzenesulfonamide"
                    | "benzoic acid"
                    | "benzaldehyde"
                    | "benzonitrile"
                    | "acetophenone"
                    | "benzamide"
                    | "phenol"
                    | "aniline"
                    | "anisole"
                    | "toluene"
                    | "benzene"
            );
            let ring_order: Vec<usize> = if is_hetero {
                let rings = mol.sssr_rings();
                let ring = rings.first().cloned().unwrap_or_default();
                let n_r = ring.len();
                let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
                    "O" => 0usize,
                    "S" => 1,
                    "N" if mol.total_h_count(a) >= 1 => 2,
                    "N" => 3,
                    _ => 9,
                };
                let het_pos = (0..n_r)
                    .filter(|&i| het_prio(ring[i]) < 9)
                    .min_by_key(|&i| het_prio(ring[i]))
                    .unwrap_or(0);
                let fwd: Vec<usize> = (0..n_r)
                    .filter(|&k| het_prio(ring[(het_pos + k) % n_r]) < 9)
                    .collect();
                let rev: Vec<usize> = (0..n_r)
                    .filter(|&k| het_prio(ring[(het_pos + n_r - k) % n_r]) < 9)
                    .collect();
                let dir: isize = if rev < fwd { -1 } else { 1 };
                (0..n_r)
                    .map(|k| {
                        ring[(het_pos as isize + k as isize * dir).rem_euclid(n_r as isize)
                            as usize]
                    })
                    .collect()
            } else {
                (0..mol.atoms.len())
                    .filter(|&i| mol.atoms[i].element == "C" && mol.aromatic_atoms()[i])
                    .collect()
            };
            let prefix = prefix.trim_end_matches('-');
            if !prefix.is_empty() {
                let subs = parse_substituent_list(prefix)?;
                for (loc, sub) in subs {
                    if loc == 0 || loc > ring_order.len() {
                        return Err(format!("invalid ring locant {loc} for '{parent}'"));
                    }
                    let target = ring_order[loc - 1];
                    attach_substituent(&mut mol, target, &sub)?;
                }
            }
            mol.name = Some(trimmed.to_string());
            mol.generate_2d_coords_if_missing();
            return Ok(mol);
        }
    }

    // Handle saturated monocyclic heterocycles (oxirane, oxolane, oxane, pyrrolidine,
    // piperidine, piperazine, morpholine, 1,3-dioxolane, 1,4-dioxane, thiirane, etc.)
    // with arbitrary recursive substituents and CIP (R)/(S) stereodescriptors.
    if let Some(mut mol) = try_parse_saturated_heterocycle(core, &stereo_descs)? {
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle bicyclo[a.b.c]<alkane> and spiro[a.b]<alkane>.
    if let Some(mol) = try_parse_bicyclo_or_spiro(core)? {
        let mut mol = mol;
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle cyclo- parents (e.g. cyclohexane, 2-methylcyclohexan-1-ol, cyclohexanone).
    if let Some((prefix, rest)) = split_cyclo_parent(core) {
        let mut mol = build_cyclo_mol(rest)?;
        let subs = parse_substituent_list(prefix)?;
        let ring_len = mol.atoms.iter().filter(|a| a.element == "C").count();
        for (loc, sub) in subs {
            if loc == 0 || loc > ring_len {
                return Err(format!("invalid cyclo locant {loc}"));
            }
            attach_substituent(&mut mol, loc - 1, &sub)?;
        }
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    // Handle linear / branched alkanes, alkenes, alkynes, alcohols, ketones, acids, amines, nitriles.
    if let Ok(mut mol) = parse_acyclic_iupac(core) {
        // Apply leading CIP stereodescriptors (R/S at chain locant, E/Z at double bond locant).
        for (loc_opt, ch) in &stereo_descs {
            let loc = loc_opt.unwrap_or(1);
            match ch {
                'r' | 'R' if loc >= 1 && loc <= mol.atoms.len() => {
                    mol.atoms[loc - 1].stereo_tag = crate::chem_analyt::AtomStereoTag::R;
                }
                's' | 'S' if loc >= 1 && loc <= mol.atoms.len() => {
                    mol.atoms[loc - 1].stereo_tag = crate::chem_analyt::AtomStereoTag::S;
                }
                'e' | 'E' if loc >= 1 && loc < mol.atoms.len() => {
                    if let Some(bi) = mol.bond_between(loc - 1, loc) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                    }
                }
                'z' | 'Z' if loc >= 1 && loc < mol.atoms.len() => {
                    if let Some(bi) = mol.bond_between(loc - 1, loc) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                    }
                }
                _ => {}
            }
        }
        mol.name = Some(trimmed.to_string());
        mol.generate_2d_coords_if_missing();
        return Ok(mol);
    }

    Err(format!("unsupported IUPAC name: '{trimmed}'"))
}

pub fn iupac_name_to_smiles(name: &str) -> Result<String, String> {
    let mol = iupac_name_to_mol(name)?;
    Ok(mol.to_smiles())
}

fn strip_leading_stereo(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        if cur.starts_with('(') {
            if let Some(close) = cur.find(")-") {
                cur = &cur[close + 2..];
                continue;
            }
        }
        if let Some(rest) = cur.strip_prefix("cis-") {
            cur = rest;
            continue;
        }
        if let Some(rest) = cur.strip_prefix("trans-") {
            cur = rest;
            continue;
        }
        if let Some(rest) = cur.strip_prefix("o-") {
            // Leave o-/m-/p- as numeric handled separately if needed.
            let _ = rest;
            break;
        }
        break;
    }
    cur
}

fn parse_alkyl_prefix_len(s: &str) -> Result<usize, String> {
    let stem = s
        .trim()
        .strip_suffix("yl")
        .ok_or_else(|| format!("expected alkyl group ending in '-yl', got '{s}'"))?;
    stem_to_length(stem).ok_or_else(|| format!("unknown alkyl stem '{stem}'"))
}

fn build_carboxylic_acid_from_stem(raw_stem: &str) -> Result<AnalytMol, String> {
    let s = raw_stem.trim();
    if s == "benz" || s == "benzo" {
        return AnalytMol::from_smiles("O=C(O)c1ccccc1");
    }
    let clean = s
        .strip_suffix("an")
        .or_else(|| s.strip_suffix('a'))
        .unwrap_or(s);
    let len =
        stem_to_length(clean).ok_or_else(|| format!("unknown carboxylate stem '{raw_stem}'"))?;
    let mut mol = AnalytMol::new();
    let mut prev = None;
    for _ in 0..len {
        let c = mol.add_atom(AnalytAtom::new("C"));
        if let Some(p) = prev {
            mol.add_bond(AnalytBond::single(p, c));
        }
        prev = Some(c);
    }
    let c_term = prev.unwrap();
    let o_dbl = mol.add_atom(AnalytAtom::new("O"));
    let o_oh = mol.add_atom(AnalytAtom::new("O"));
    mol.add_bond(AnalytBond::double(c_term, o_dbl));
    mol.add_bond(AnalytBond::single(c_term, o_oh));
    Ok(mol)
}

fn find_acid_oh(mol: &AnalytMol) -> Result<usize, String> {
    let adj = mol.adjacency();
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element == "O" && adj[i].len() == 1 {
            let (nb, bi) = adj[i][0];
            if mol.bonds[bi].order == 1
                && mol.atoms[nb].element == "C"
                && adj[nb].iter().any(|&(o2, bi2)| {
                    o2 != i && mol.atoms[o2].element == "O" && mol.bonds[bi2].order == 2
                })
            {
                return Ok(i);
            }
        }
    }
    Err("could not locate carboxylic acid -OH oxygen".to_string())
}

fn split_cyclo_parent(s: &str) -> Option<(&str, &str)> {
    let idx = s.find("cyclo")?;
    let prefix = s[..idx].trim_end_matches('-');
    // Ensure "cyclo" isn't part of a substituent like "cyclopropyl-".
    let after = &s[idx + 5..];
    if after.starts_with("propyl")
        || after.starts_with("butyl")
        || after.starts_with("pentyl")
        || after.starts_with("hexyl")
    {
        return None;
    }
    Some((prefix, &s[idx + 5..]))
}

fn build_cyclo_mol(after_cyclo: &str) -> Result<AnalytMol, String> {
    let (stem_part, unsats, suffix) = split_root_unsats_and_suffix(after_cyclo)?;
    let n = stem_to_length(stem_part)
        .ok_or_else(|| format!("unknown cycloalkane stem '{stem_part}'"))?;
    if n < 3 {
        return Err(format!("cycloalkane ring size {n} too small"));
    }
    let mut mol = AnalytMol::new();
    for _ in 0..n {
        mol.add_atom(AnalytAtom::new("C"));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        mol.add_bond(AnalytBond::single(i, j));
    }
    for (ord, locs) in unsats {
        let target_locs = if locs.is_empty() { vec![1] } else { locs };
        for loc in target_locs {
            if loc >= 1 && loc <= n {
                if let Some(bi) = mol.bond_between(loc - 1, loc % n) {
                    mol.bonds[bi].order = ord;
                }
            }
        }
    }
    if let Some((suf, locs)) = suffix {
        let target_locs = if locs.is_empty() { vec![1] } else { locs };
        for loc in target_locs {
            if loc == 0 || loc > n {
                return Err(format!("invalid suffix locant {loc}"));
            }
            apply_suffix(&mut mol, loc - 1, suf)?;
        }
    }
    Ok(mol)
}

fn parse_acyclic_iupac(core: &str) -> Result<AnalytMol, String> {
    // Handle carboxylic acids with space: "<alkanoic> acid".
    let (work, is_acid) = if let Some(base) = core.strip_suffix(" acid") {
        (base.trim(), true)
    } else {
        (core, false)
    };

    // Find the root stem by scanning known alkane stems outside parentheses/brackets.
    let mut matched_root: Option<(usize, usize, usize)> = None; // (start, end, chain_len)
    let mut depth_mask = vec![0usize; work.len()];
    let mut cur_d = 0usize;
    for (bi, ch) in work.char_indices() {
        if ch == '(' || ch == '[' {
            cur_d += 1;
            depth_mask[bi] = cur_d;
        } else if ch == ')' || ch == ']' {
            depth_mask[bi] = cur_d;
            cur_d = cur_d.saturating_sub(1);
        } else {
            depth_mask[bi] = cur_d;
        }
    }
    // Sort stems by byte length descending so "meth" beats "eth" in "methanol",
    // "undec" beats "dec", etc.
    let mut stems: Vec<(usize, String)> = (1..=30).map(|n| (n, alkane_stem(n))).collect();
    stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
    for (n, stem) in stems {
        let mut search_end = work.len();
        while let Some(pos) = work[..search_end].rfind(&stem) {
            search_end = pos;
            if depth_mask.get(pos).copied().unwrap_or(0) != 0 {
                continue;
            }
            let after = &work[pos + stem.len()..];
            if (after.starts_with("an")
                || after.starts_with("en")
                || after.starts_with("yn")
                || after.starts_with("a-")
                || after.starts_with('-')
                || (is_acid && after.starts_with("oic")))
                && !after.starts_with("yl")
            {
                matched_root = Some((pos, pos + stem.len(), n));
                break;
            }
        }
        if matched_root.is_some() {
            break;
        }
    }
    let Some((r_start, r_end, chain_len)) = matched_root else {
        return Err(format!("could not parse root stem in '{core}'"));
    };

    let prefix = work[..r_start].trim_end_matches('-');
    let tail = if is_acid {
        work[r_end..].strip_suffix("oic").unwrap_or(&work[r_end..])
    } else {
        &work[r_end..]
    };

    let mut mol = AnalytMol::new();
    for _ in 0..chain_len {
        mol.add_atom(AnalytAtom::new("C"));
    }
    for i in 0..(chain_len - 1) {
        mol.add_bond(AnalytBond::single(i, i + 1));
    }

    // Parse unsaturation (including combined enynes/polyenes) and functional-group suffix in tail.
    let synth_tail = format!("meth{tail}");
    let (_, unsats, suffix) = split_root_unsats_and_suffix(&synth_tail)?;
    for (ord, locs) in unsats {
        let target_locs = if locs.is_empty() { vec![1] } else { locs };
        for loc in target_locs {
            if loc >= 1 && loc < chain_len {
                if let Some(bi) = mol.bond_between(loc - 1, loc) {
                    mol.bonds[bi].order = ord;
                }
            }
        }
    }
    let mut primary_n_idx: Option<usize> = None;
    if is_acid {
        apply_suffix(&mut mol, 0, "oic")?;
    } else if let Some((suf, locs)) = suffix {
        let target_locs = if locs.is_empty() {
            if suf == "dinitrile" {
                vec![1, chain_len]
            } else {
                vec![1]
            }
        } else {
            locs
        };
        let norm_suf = if suf == "dinitrile" { "nitrile" } else { suf };
        for loc in target_locs {
            if loc == 0 || loc > chain_len {
                return Err(format!(
                    "invalid suffix locant {loc} for chain length {chain_len}"
                ));
            }
            apply_suffix(&mut mol, loc - 1, norm_suf)?;
            if norm_suf == "amine" && primary_n_idx.is_none() {
                primary_n_idx = Some(mol.atoms.len() - 1);
            }
        }
    }

    // Attach substituents from prefix (supporting both numeric chain locants and 'N' locants for -amine).
    if !prefix.is_empty() {
        let tokens = split_top_level_dashes(prefix);
        let has_n_loc = tokens.iter().any(|t| {
            !t.is_empty()
                && t.split(',').any(|p| p == "n")
                && t.split(',')
                    .all(|p| p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit())))
        });
        if has_n_loc {
            let n_target = primary_n_idx
                .ok_or_else(|| format!("'N' locant without amine suffix in '{core}'"))?;
            let mut pending: Vec<String> = Vec::new();
            for tok in tokens {
                let is_loc = !tok.is_empty()
                    && tok.split(',').all(|p| {
                        p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                    });
                if is_loc {
                    pending = tok.split(',').map(str::to_string).collect();
                    continue;
                }
                let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
                let sub_name = strip_sub_mult_prefix(sub_tok);
                if pending.is_empty() {
                    attach_substituent(&mut mol, 0, sub_name)?;
                } else {
                    for l in pending.drain(..) {
                        if l == "n" {
                            attach_substituent(&mut mol, n_target, sub_name)?;
                        } else if let Ok(num) = l.parse::<usize>() {
                            if num == 0 || num > chain_len {
                                return Err(format!(
                                    "invalid substituent locant {num} for chain length {chain_len}"
                                ));
                            }
                            attach_substituent(&mut mol, num - 1, sub_name)?;
                        }
                    }
                }
            }
        } else {
            let subs = parse_substituent_list(prefix)?;
            for (loc, sub) in subs {
                if loc == 0 || loc > chain_len {
                    return Err(format!(
                        "invalid substituent locant {loc} for chain length {chain_len}"
                    ));
                }
                attach_substituent(&mut mol, loc - 1, &sub)?;
            }
        }
    }

    Ok(mol)
}

#[allow(clippy::type_complexity)]
fn split_root_and_suffix(
    text: &str,
) -> Result<(&str, Option<(u8, Vec<usize>)>, Option<(&str, Vec<usize>)>), String> {
    let (stem, unsats, suf) = split_root_unsats_and_suffix(text)?;
    Ok((stem, unsats.into_iter().next(), suf))
}

#[allow(clippy::type_complexity)]
fn split_root_unsats_and_suffix(
    text: &str,
) -> Result<(&str, Vec<(u8, Vec<usize>)>, Option<(&str, Vec<usize>)>), String> {
    let s = text.trim();
    // Helper: consume chained `-<locs>-(en|dien|...|yn|diyn|...)` segments from the front.
    fn consume_unsat_segments(mut rem: &str) -> (Vec<(u8, Vec<usize>)>, &str) {
        let mut out = Vec::new();
        loop {
            let trimmed = rem.strip_prefix('-').unwrap_or(rem);
            let Some((loc_str, after_loc)) = trimmed.split_once('-') else {
                break;
            };
            let locs = parse_locant_csv(loc_str);
            if locs.is_empty() {
                break;
            }
            let mut matched: Option<(u8, usize)> = None;
            for (tok, ord) in [
                ("tetraen", 2u8),
                ("trien", 2),
                ("dien", 2),
                ("en", 2),
                ("tetrayn", 3),
                ("triyn", 3),
                ("diyn", 3),
                ("yn", 3),
            ] {
                if after_loc.starts_with(tok) {
                    matched = Some((ord, tok.len()));
                    break;
                }
            }
            let Some((ord, consumed)) = matched else {
                break;
            };
            out.push((ord, locs));
            rem = &after_loc[consumed..];
            // Strip optional elided 'e' only if nothing more or a suffix follows.
            if let Some(after_e) = rem.strip_prefix('e') {
                if after_e.is_empty() || after_e.starts_with('-') {
                    rem = after_e;
                }
            }
        }
        (out, rem)
    }

    // Match stem before "an", "en", "yn", or "a-"/"-" followed by unsaturation locants.
    for (idx, _) in s.char_indices() {
        let rest = &s[idx..];
        if let Some(after_an) = rest.strip_prefix("an") {
            let stem = &s[..idx];
            if stem_to_length(stem).is_some() {
                let suf = parse_suffix_tail(after_an);
                return Ok((stem, Vec::new(), suf));
            }
        }
        if let Some(after_en) = rest.strip_prefix("en") {
            let stem = &s[..idx];
            if stem_to_length(stem).is_some() {
                let mut unsats = vec![(2, vec![1])];
                let after_e = after_en.strip_prefix('e').unwrap_or(after_en);
                let (more, rem) = consume_unsat_segments(after_e);
                unsats.extend(more);
                let suf = parse_suffix_tail(rem);
                return Ok((stem, unsats, suf));
            }
        }
        if let Some(after_yn) = rest.strip_prefix("yn") {
            let stem = &s[..idx];
            if stem_to_length(stem).is_some() {
                let suf = parse_suffix_tail(after_yn);
                return Ok((stem, vec![(3, vec![1])], suf));
            }
        }
        if rest.starts_with('-') || rest.starts_with("a-") {
            let stem = &s[..idx];
            if stem_to_length(stem).is_some() {
                let trimmed = rest.strip_prefix('a').unwrap_or(rest);
                let (unsats, rem) = consume_unsat_segments(trimmed);
                if !unsats.is_empty() {
                    return Ok((stem, unsats, parse_suffix_tail(rem)));
                }
            }
        }
    }
    Err(format!("could not split root and suffix in '{text}'"))
}

fn parse_suffix_tail(raw: &str) -> Option<(&str, Vec<usize>)> {
    let t = raw.trim().trim_start_matches('e').trim_start_matches('-');
    if t.is_empty() {
        return None;
    }
    if let Some((loc_str, rest)) = t.split_once('-') {
        let locs = parse_locant_csv(loc_str);
        if !locs.is_empty() {
            return Some((strip_mult_prefix(rest), locs));
        }
    }
    Some((strip_mult_prefix(t), Vec::new()))
}

fn strip_mult_prefix(s: &str) -> &str {
    for p in ["tetra", "tri", "di"] {
        if let Some(rest) = s.strip_prefix(p) {
            if matches!(
                rest,
                "ol" | "one" | "al" | "amine" | "ene" | "en" | "yne" | "yn"
            ) {
                return rest;
            }
        }
    }
    s
}

fn apply_suffix(mol: &mut AnalytMol, target: usize, suffix: &str) -> Result<(), String> {
    match suffix {
        "ol" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o));
        }
        "one" | "al" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::double(target, o));
        }
        "oic" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::double(target, o1));
            mol.add_bond(AnalytBond::single(target, o2));
        }
        "amine" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, n));
        }
        "nitrile" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::triple(target, n));
        }
        "thiol" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            mol.add_bond(AnalytBond::single(target, s));
        }
        _ => return Err(format!("unsupported IUPAC suffix '{suffix}'")),
    }
    Ok(())
}

fn parse_locant_csv(s: &str) -> Vec<usize> {
    s.split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect()
}

fn split_top_level_dashes(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            '-' if depth == 0 => {
                if i > start {
                    out.push(&s[start..i]);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn unwrap_one_enclosing(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let (open, close) = match (bytes[0], bytes[bytes.len() - 1]) {
        (b'(', b')') => ('(', ')'),
        (b'[', b']') => ('[', ']'),
        (b'{', b'}') => ('{', '}'),
        _ => return None,
    };
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return if i + ch.len_utf8() == s.len() {
                    Some(&s[1..s.len() - 1])
                } else {
                    None
                };
            }
        }
    }
    None
}

fn parse_substituent_list(prefix: &str) -> Result<Vec<(usize, String)>, String> {
    let p = prefix.trim().trim_end_matches('-');
    if p.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    // Bracket-aware split on top-level '-' so compound prefixes such as
    // "(3-bromo-4,5-dimethoxy-2-nitrophenyl)", "(1-ethoxyethyl)", and
    // "(bromomethyl)" stay intact as single tokens.
    let tokens = split_top_level_dashes(p);
    let mut pending_locs: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        let is_loc = !tok.is_empty() && tok.chars().all(|c| c.is_ascii_digit() || c == ',');
        if is_loc {
            let locs = parse_locant_csv(tok);
            if locs.is_empty() || locs.contains(&0) {
                return Err(format!("invalid locant '{tok}' in '{prefix}'"));
            }
            pending_locs = locs;
            i += 1;
            continue;
        }
        // Handle multiplicative prefix bis/tris/tetrakis + wrapped substituent.
        let (tok_clean, mult_wrapped) = if let Some(r) = tok.strip_prefix("bis") {
            if unwrap_one_enclosing(r).is_some() {
                (r, 2usize)
            } else {
                (tok, 1)
            }
        } else if let Some(r) = tok.strip_prefix("tris") {
            if unwrap_one_enclosing(r).is_some() {
                (r, 3)
            } else {
                (tok, 1)
            }
        } else if let Some(r) = tok.strip_prefix("tetrakis") {
            if unwrap_one_enclosing(r).is_some() {
                (r, 4)
            } else {
                (tok, 1)
            }
        } else {
            (tok, 1)
        };
        if let Some(inner) = unwrap_one_enclosing(tok_clean) {
            if pending_locs.is_empty() {
                for _ in 0..mult_wrapped {
                    out.push((1, inner.to_string()));
                }
            } else {
                for loc in pending_locs.drain(..) {
                    out.push((loc, inner.to_string()));
                }
            }
            i += 1;
            continue;
        }
        let merged: String;
        let sub_tok = if tok == "tert" && i + 1 < tokens.len() && tokens[i + 1] == "butyl" {
            i += 1;
            merged = "tert-butyl".to_string();
            merged.as_str()
        } else if tok == "tert" && i + 1 < tokens.len() && tokens[i + 1] == "butoxy" {
            i += 1;
            merged = "tert-butoxy".to_string();
            merged.as_str()
        } else if tok.contains('(') || tok.contains('[') {
            // Compound substituent with trailing suffix, e.g., "(4-methoxyphenyl)methyl".
            tok
        } else {
            tok
        };
        if sub_tok.contains('(') || sub_tok.contains('[') {
            if pending_locs.is_empty() {
                out.push((1, sub_tok.to_string()));
            } else {
                for loc in pending_locs.drain(..) {
                    out.push((loc, sub_tok.to_string()));
                }
            }
            i += 1;
            continue;
        }
        if !sub_tok.chars().all(|c| c.is_ascii_alphabetic() || c == '-') {
            return Err(format!("invalid substituent token '{tok}' in '{prefix}'"));
        }
        let (mult_cnt, sub_name) = strip_sub_mult_prefix_with_count(sub_tok);
        if pending_locs.is_empty() {
            for _ in 0..mult_cnt {
                out.push((1, sub_name.to_string()));
            }
        } else {
            for loc in pending_locs.drain(..) {
                out.push((loc, sub_name.to_string()));
            }
        }
        i += 1;
    }
    if !pending_locs.is_empty() {
        return Err(format!("dangling locant in '{prefix}'"));
    }
    Ok(out)
}

fn try_parse_bicyclo_or_spiro(core: &str) -> Result<Option<AnalytMol>, String> {
    if let Some(rest) = core.strip_prefix("bicyclo[") {
        let Some((desc, tail)) = rest.split_once(']') else {
            return Err(format!("malformed bicyclo descriptor in '{core}'"));
        };
        let parts: Vec<usize> = desc
            .split('.')
            .map(|x| x.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("invalid bicyclo bridge lengths '{desc}'"))?;
        if parts.len() != 3 {
            return Err(format!("bicyclo requires 3 bridge lengths, got '{desc}'"));
        }
        let total = 2 + parts[0] + parts[1] + parts[2];
        let tail_stem = tail
            .strip_suffix("ane")
            .ok_or_else(|| format!("unsupported bicyclo suffix in '{core}'"))?;
        let named_len = stem_to_length(tail_stem)
            .ok_or_else(|| format!("unknown bicyclo stem '{tail_stem}'"))?;
        if named_len != total {
            return Err(format!(
                "bicyclo[{desc}] has {total} atoms, stem says {named_len}"
            ));
        }
        let mut mol = AnalytMol::new();
        let b0 = mol.add_atom(AnalytAtom::new("C"));
        let b1 = mol.add_atom(AnalytAtom::new("C"));
        for &blen in &parts {
            let mut prev = b0;
            for _ in 0..blen {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
            mol.add_bond(AnalytBond::single(prev, b1));
        }
        return Ok(Some(mol));
    }
    if let Some(rest) = core.strip_prefix("spiro[") {
        let Some((desc, tail)) = rest.split_once(']') else {
            return Err(format!("malformed spiro descriptor in '{core}'"));
        };
        let parts: Vec<usize> = desc
            .split('.')
            .map(|x| x.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("invalid spiro ring lengths '{desc}'"))?;
        if parts.len() != 2 || parts[0] < 2 || parts[1] < 2 {
            return Err(format!("invalid spiro descriptor '{desc}'"));
        }
        let total = 1 + parts[0] + parts[1];
        let tail_stem = tail
            .strip_suffix("ane")
            .ok_or_else(|| format!("unsupported spiro suffix in '{core}'"))?;
        let named_len =
            stem_to_length(tail_stem).ok_or_else(|| format!("unknown spiro stem '{tail_stem}'"))?;
        if named_len != total {
            return Err(format!(
                "spiro[{desc}] has {total} atoms, stem says {named_len}"
            ));
        }
        let mut mol = AnalytMol::new();
        let s = mol.add_atom(AnalytAtom::new("C"));
        for &alen in &parts {
            let mut prev = s;
            for _ in 0..alen {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
            mol.add_bond(AnalytBond::single(prev, s));
        }
        return Ok(Some(mol));
    }
    Ok(None)
}

fn strip_sub_mult_prefix_with_count(s: &str) -> (usize, &str) {
    // Do not strip "tri-" / "di-" inside intrinsic substituent names.
    if matches!(
        s,
        "trifluoromethyl"
            | "trichloromethyl"
            | "dimethylamino"
            | "diethylamino"
            | "tert-butyl"
            | "tert-butoxy"
            | "dichloromethyl"
            | "difluoromethyl"
            | "diazo"
            | "dithio"
    ) {
        return (1, s);
    }
    // Do not misparse n-alkane stems (e.g., penta-, hexa-, hepta-, octa-, nona-,
    // deca-, undeca-, dodeca-) inside alkanoyloxy/anoyl/anesulfonyl names as
    // multiplicative prefixes.
    if s.strip_suffix("anoyloxy")
        .and_then(stem_to_length)
        .is_some()
        || s.strip_suffix("anoylamino")
            .and_then(stem_to_length)
            .is_some()
        || s.strip_suffix("anesulfonyl")
            .and_then(stem_to_length)
            .is_some()
        || s.strip_suffix("anesulfinyl")
            .and_then(stem_to_length)
            .is_some()
        || s.strip_suffix("anoyl").and_then(stem_to_length).is_some()
    {
        return (1, s);
    }
    for (p, cnt) in [
        ("dodeca", 12usize),
        ("undeca", 11),
        ("deca", 10),
        ("nona", 9),
        ("octa", 8),
        ("hepta", 7),
        ("hexa", 6),
        ("penta", 5),
        ("tetra", 4),
        ("tri", 3),
        ("di", 2),
    ] {
        if let Some(rest) = s.strip_prefix(p) {
            if rest.len() >= 3 {
                return (cnt, rest);
            }
        }
    }
    (1, s)
}

fn strip_sub_mult_prefix(s: &str) -> &str {
    strip_sub_mult_prefix_with_count(s).1
}

fn dec_implicit_h(mol: &mut AnalytMol, target: usize, by: u8) {
    if let Some(h) = mol.atoms[target].implicit_h.as_mut() {
        *h = h.saturating_sub(by);
    }
}

fn attach_substituent(mol: &mut AnalytMol, target: usize, sub: &str) -> Result<(), String> {
    attach_substituent_rec(mol, target, sub, 0)
}

fn attach_substituent_rec(
    mol: &mut AnalytMol,
    target: usize,
    raw_sub: &str,
    depth: usize,
) -> Result<(), String> {
    if depth > 8 {
        return Err(format!("substituent nesting too deep: '{raw_sub}'"));
    }
    let sub_trimmed = raw_sub.trim();
    let sub_unwrapped = unwrap_one_enclosing(sub_trimmed).unwrap_or(sub_trimmed);
    let sub_stereo = parse_leading_stereo(sub_unwrapped);
    let sub = strip_leading_stereo(sub_unwrapped);
    let added_order = match sub {
        "oxo" | "methylidene" | "sulfanylidene" => 2u8,
        _ => 1u8,
    };
    dec_implicit_h(mol, target, added_order);
    let _ = &sub_stereo;
    match sub {
        "fluoro" => {
            let a = mol.add_atom(AnalytAtom::new("F"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "chloro" => {
            let a = mol.add_atom(AnalytAtom::new("Cl"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "bromo" => {
            let a = mol.add_atom(AnalytAtom::new("Br"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "iodo" => {
            let a = mol.add_atom(AnalytAtom::new("I"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "hydroxy" => {
            let a = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "oxo" => {
            let a = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::double(target, a));
        }
        "sulfanylidene" => {
            let a = mol.add_atom(AnalytAtom::new("S"));
            mol.add_bond(AnalytBond::double(target, a));
        }
        "methylidene" => {
            let a = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::double(target, a));
        }
        "nitroso" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::double(n, o));
        }
        "amino" => {
            let a = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, a));
        }
        "nitro" => {
            let n = mol.add_atom(AnalytAtom::new("N").with_charge(1));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O").with_charge(-1));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::double(n, o1));
            mol.add_bond(AnalytBond::single(n, o2));
        }
        "cyano" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::triple(c, n));
        }
        "acetyloxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "propanoyloxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::single(c2, c3));
        }
        "formyloxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
        }
        "sulfanyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            mol.add_bond(AnalytBond::single(target, s));
        }
        "tert-butyl" | "tertbutyl" => {
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c0));
            mol.add_bond(AnalytBond::single(c0, c1));
            mol.add_bond(AnalytBond::single(c0, c2));
            mol.add_bond(AnalytBond::single(c0, c3));
        }
        "trifluoromethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c));
            for _ in 0..3 {
                let f = mol.add_atom(AnalytAtom::new("F"));
                mol.add_bond(AnalytBond::single(c, f));
            }
        }
        "trichloromethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c));
            for _ in 0..3 {
                let cl = mol.add_atom(AnalytAtom::new("Cl"));
                mol.add_bond(AnalytBond::single(c, cl));
            }
        }
        "sulfo" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let o3 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::double(s, o1));
            mol.add_bond(AnalytBond::double(s, o2));
            mol.add_bond(AnalytBond::single(s, o3));
        }
        "sulfamoyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::double(s, o1));
            mol.add_bond(AnalytBond::double(s, o2));
            mol.add_bond(AnalytBond::single(s, n));
        }
        "methanesulfonyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::double(s, o1));
            mol.add_bond(AnalytBond::double(s, o2));
            mol.add_bond(AnalytBond::single(s, c));
        }
        "methanesulfinyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::double(s, o));
            mol.add_bond(AnalytBond::single(s, c));
        }
        "methylsulfanyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::single(s, c));
        }
        "ethylsulfanyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, s));
            mol.add_bond(AnalytBond::single(s, c1));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "acetamido" | "acetylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::double(c1, o));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "propanoylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::double(c1, o));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::single(c2, c3));
        }
        "benzoylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::double(c1, o));
            attach_substituent_rec(mol, c1, "phenyl", depth + 1)?;
        }
        "formamido" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::double(c1, o));
        }
        "methylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c));
        }
        "ethylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "dimethylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::single(n, c2));
        }
        "diethylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            let c4 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, n));
            mol.add_bond(AnalytBond::single(n, c1));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::single(n, c3));
            mol.add_bond(AnalytBond::single(c3, c4));
        }
        "aminomethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::single(c, n));
        }
        "chloromethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let cl = mol.add_atom(AnalytAtom::new("Cl"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::single(c, cl));
        }
        "bromomethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let br = mol.add_atom(AnalytAtom::new("Br"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::single(c, br));
        }
        "fluoromethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let f = mol.add_atom(AnalytAtom::new("F"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::single(c, f));
        }
        "ethynyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::triple(c1, c2));
        }
        "methoxycarbonyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::double(c1, o1));
            mol.add_bond(AnalytBond::single(c1, o2));
            mol.add_bond(AnalytBond::single(o2, c2));
        }
        "ethoxycarbonyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::double(c1, o1));
            mol.add_bond(AnalytBond::single(c1, o2));
            mol.add_bond(AnalytBond::single(o2, c2));
            mol.add_bond(AnalytBond::single(c2, c3));
        }
        "acetyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::double(c1, o));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "propanoyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::double(c1, o));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::single(c2, c3));
        }
        "carbamoyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::double(c, o));
            mol.add_bond(AnalytBond::single(c, n));
        }
        "carboxy" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::double(c, o1));
            mol.add_bond(AnalytBond::single(c, o2));
        }
        "formyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::double(c, o));
        }
        "hydroxymethyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::single(c, o));
        }
        "methoxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, c));
        }
        "ethoxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, c1));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "isopropyl" => {
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c0));
            mol.add_bond(AnalytBond::single(c0, c1));
            mol.add_bond(AnalytBond::single(c0, c2));
        }
        "trimethylsilyloxy" | "(trimethylsilyl)oxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let si = mol.add_atom(AnalytAtom::new("Si"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, si));
            for _ in 0..3 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(si, c));
            }
        }
        "phenyl" => {
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            let mut prev = c0;
            mol.add_bond(AnalytBond::single(target, c0));
            for i in 1..6 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::aromatic_bond(
                    prev,
                    c,
                    if i % 2 == 1 { 2 } else { 1 },
                ));
                prev = c;
            }
            mol.add_bond(AnalytBond::aromatic_bond(prev, c0, 1));
        }
        "prop-2-en-1-yl" | "allyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::double(c2, c3));
        }
        "ethenyl" | "vinyl" => {
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c1));
            mol.add_bond(AnalytBond::double(c1, c2));
        }
        "tert-butoxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, c0));
            for _ in 0..3 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(c0, c));
            }
        }
        "propan-2-yloxy" | "isopropoxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, c0));
            mol.add_bond(AnalytBond::single(c0, c1));
            mol.add_bond(AnalytBond::single(c0, c2));
        }
        "phenoxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o));
            attach_substituent_rec(mol, o, "phenyl", depth + 1)?;
        }
        "benzyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, c));
            attach_substituent_rec(mol, c, "phenyl", depth + 1)?;
        }
        "benzyloxy" => {
            let o = mol.add_atom(AnalytAtom::new("O"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o));
            mol.add_bond(AnalytBond::single(o, c));
            attach_substituent_rec(mol, c, "phenyl", depth + 1)?;
        }
        "benzoyl" => {
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, c));
            mol.add_bond(AnalytBond::double(c, o));
            attach_substituent_rec(mol, c, "phenyl", depth + 1)?;
        }
        "benzoyloxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c));
            mol.add_bond(AnalytBond::double(c, o2));
            attach_substituent_rec(mol, c, "phenyl", depth + 1)?;
        }
        "phenylamino" => {
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(target, n));
            attach_substituent_rec(mol, n, "phenyl", depth + 1)?;
        }
        "phenylsulfanyl" => {
            let s = mol.add_atom(AnalytAtom::new("S"));
            mol.add_bond(AnalytBond::single(target, s));
            attach_substituent_rec(mol, s, "phenyl", depth + 1)?;
        }
        "formoxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
        }
        "acetoxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            mol.add_bond(AnalytBond::single(c1, c2));
        }
        "propionyloxy" | "propionoxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let c2 = mol.add_atom(AnalytAtom::new("C"));
            let c3 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            mol.add_bond(AnalytBond::single(c1, c2));
            mol.add_bond(AnalytBond::single(c2, c3));
        }
        "butanoyloxy" | "butyryloxy" | "butyroxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            let mut prev = c1;
            for _ in 0..3 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
        }
        "pentanoyloxy" | "valeryloxy" | "valeroxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            let mut prev = c1;
            for _ in 0..4 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
        }
        "hexanoyloxy" | "caproyloxy" | "caprooxy" => {
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::single(target, o1));
            mol.add_bond(AnalytBond::single(o1, c1));
            mol.add_bond(AnalytBond::double(c1, o2));
            let mut prev = c1;
            for _ in 0..5 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
        }
        _ => {
            if let Some(len) = sub.strip_suffix("yl").and_then(stem_to_length) {
                let mut prev = target;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(len) = sub
                .strip_prefix("cyclo")
                .and_then(|r| r.strip_suffix("yl"))
                .and_then(stem_to_length)
            {
                if len < 3 {
                    return Err(format!("invalid cycloalkyl '{sub}'"));
                }
                let c0 = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(target, c0));
                let mut prev = c0;
                for _ in 1..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
                mol.add_bond(AnalytBond::single(prev, c0));
            } else if let Some(len) = sub.strip_suffix("oxy").and_then(|st| {
                if matches!(
                    st,
                    "form" | "acet" | "propion" | "butyr" | "valer" | "capro"
                ) {
                    None
                } else {
                    stem_to_length(st)
                }
            }) {
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, o));
                let mut prev = o;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(pref_raw) = sub.strip_suffix("phenoxy") {
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, o));
                let ph_sub = if pref_raw.is_empty() {
                    "phenyl".to_string()
                } else {
                    format!("{pref_raw}phenyl")
                };
                attach_substituent_rec(mol, o, &ph_sub, depth + 1)?;
            } else if let Some(len) = sub.strip_suffix("ylsulfanyl").and_then(stem_to_length) {
                let s = mol.add_atom(AnalytAtom::new("S"));
                mol.add_bond(AnalytBond::single(target, s));
                let mut prev = s;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(len) = sub.strip_suffix("ylamino").and_then(stem_to_length) {
                let n = mol.add_atom(AnalytAtom::new("N"));
                mol.add_bond(AnalytBond::single(target, n));
                let mut prev = n;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(len) = sub.strip_suffix("anesulfonyl").and_then(stem_to_length) {
                let s = mol.add_atom(AnalytAtom::new("S"));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, s));
                mol.add_bond(AnalytBond::double(s, o1));
                mol.add_bond(AnalytBond::double(s, o2));
                let mut prev = s;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(len) = sub.strip_suffix("anesulfinyl").and_then(stem_to_length) {
                let s = mol.add_atom(AnalytAtom::new("S"));
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, s));
                mol.add_bond(AnalytBond::double(s, o));
                let mut prev = s;
                for _ in 0..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if let Some(len) = sub.strip_suffix("anoyloxy").and_then(stem_to_length) {
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let c1 = mol.add_atom(AnalytAtom::new("C"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, o1));
                mol.add_bond(AnalytBond::single(o1, c1));
                mol.add_bond(AnalytBond::double(c1, o2));
                let mut prev = c1;
                for _ in 1..len {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    prev = c;
                }
            } else if attach_recursive_substituent(mol, target, sub, &sub_stereo, depth + 1)? {
                // Attached recursively (aryl, heteroaryl, heterocycloalkyl, alkoxy/amino/sulfanyl,
                // or branched/substituted alkyl).
            } else {
                return Err(format!("unsupported substituent '{raw_sub}'"));
            }
        }
    }
    Ok(())
}

fn try_name_two_component_salt(mol: &AnalytMol, adj: &[Vec<(usize, usize)>]) -> Option<String> {
    let n = mol.atoms.len();
    let mut seen = vec![false; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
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
            for &(v, _) in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        comps.push(comp);
    }
    if comps.len() != 2 {
        return None;
    }
    let single_ion = |c: &[usize]| -> Option<&'static str> {
        if c.len() == 1 {
            let a = &mol.atoms[c[0]];
            return match (a.element.as_str(), a.formal_charge) {
                ("Na", 1) => Some("sodium"),
                ("K", 1) => Some("potassium"),
                ("Li", 1) => Some("lithium"),
                ("Ca", 2) => Some("calcium"),
                ("Mg", 2) => Some("magnesium"),
                ("N", 1) => Some("ammonium"),
                _ => None,
            };
        }
        None
    };
    let (cation_name, anion_comp) = if let Some(cn) = single_ion(&comps[0]) {
        (cn, &comps[1])
    } else {
        let cn = single_ion(&comps[1])?;
        (cn, &comps[0])
    };
    // Identify carboxylate anion formula.
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for &i in anion_comp {
        let el = &mol.atoms[i].element;
        *counts.entry(el.clone()).or_insert(0) += 1;
        let h = mol.total_h_count(i) as usize;
        if h > 0 {
            *counts.entry("H".to_string()).or_insert(0) += h;
        }
    }
    let formula = hill_formula(&counts);
    // Two-component ionic salts (e.g., sodium acetate, potassium chloride, ammonium benzoate).
    let has_coo_minus = anion_comp
        .iter()
        .any(|&i| mol.atoms[i].element == "O" && mol.atoms[i].formal_charge == -1);
    let anion_name = if anion_comp.len() == 1 {
        let a = &mol.atoms[anion_comp[0]];
        match (a.element.as_str(), a.formal_charge) {
            ("Cl", -1) => Some("chloride"),
            ("Br", -1) => Some("bromide"),
            ("I", -1) => Some("iodide"),
            ("F", -1) => Some("fluoride"),
            ("O", -1) => Some("hydroxide"),
            _ => None,
        }
    } else if has_coo_minus {
        match formula.as_str() {
            "CHO2" => Some("formate"),
            "C2H3O2" => Some("acetate"),
            "C3H5O2" => Some("propanoate"),
            "C4H7O2" => Some("butanoate"),
            "C7H5O2" => Some("benzoate"),
            "C2F3O2" => Some("trifluoroacetate"),
            "CH3O3S" => Some("methanesulfonate"),
            "C6H5O3S" => Some("benzenesulfonate"),
            "C6H5O" => Some("phenolate"),
            "C7H5O3" => {
                // Only call salicylate if -OH is ortho to -COO- on the benzene ring.
                let is_ortho = anion_comp.iter().any(|&i| {
                    mol.atoms[i].element == "O"
                        && adj[i].len() == 1
                        && mol.atoms[adj[i][0].0].element == "C"
                        && adj[adj[i][0].0].iter().any(|&(c2, _)| {
                            mol.atoms[c2].element == "C"
                                && adj[c2].iter().any(|&(co, _)| {
                                    mol.atoms[co].element == "C"
                                        && adj[co]
                                            .iter()
                                            .filter(|&&(ox, _)| mol.atoms[ox].element == "O")
                                            .count()
                                            == 2
                                })
                        })
                });
                if is_ortho {
                    Some("salicylate")
                } else {
                    None
                }
            }
            "C3H5O3" => Some("lactate"),
            _ => None,
        }
    } else {
        None
    };
    anion_name.map(|an| format!("{cation_name} {an}"))
}

fn try_parse_two_component_salt(core: &str) -> Result<Option<AnalytMol>, String> {
    let Some((cat, an)) = core.split_once(' ') else {
        return Ok(None);
    };
    let cat_smi = match cat {
        "sodium" => "[Na+]",
        "potassium" => "[K+]",
        "lithium" => "[Li+]",
        "calcium" => "[Ca+2]",
        "magnesium" => "[Mg+2]",
        "ammonium" => "[NH4+]",
        _ => return Ok(None),
    };
    let an_smi = match an {
        "chloride" => "[Cl-]",
        "bromide" => "[Br-]",
        "iodide" => "[I-]",
        "fluoride" => "[F-]",
        "hydroxide" => "[OH-]",
        "formate" => "[O-]C=O",
        "acetate" => "[O-]C(C)=O",
        "propanoate" => "[O-]C(=O)CC",
        "butanoate" => "[O-]C(=O)CCC",
        "benzoate" => "[O-]C(=O)c1ccccc1",
        "trifluoroacetate" => "[O-]C(=O)C(F)(F)F",
        "methanesulfonate" => "CS(=O)(=O)[O-]",
        "benzenesulfonate" => "O=S(=O)([O-])c1ccccc1",
        "phenolate" => "[O-]c1ccccc1",
        "salicylate" => "[O-]C(=O)c1ccccc1O",
        "lactate" => "CC(O)C(=O)[O-]",
        _ => return Ok(None),
    };
    Ok(Some(AnalytMol::from_smiles(&format!(
        "{cat_smi}.{an_smi}"
    ))?))
}

fn try_parse_sulfur_bridged_alkane(core: &str) -> Result<Option<AnalytMol>, String> {
    let Some(rest) = core.strip_prefix('(') else {
        return Ok(None);
    };
    let Some((inner, tail)) = rest.split_once(')') else {
        return Ok(None);
    };
    let (op, s1_stem) = if let Some(s) = inner.strip_suffix("anesulfonyl") {
        ("sulfonyl", s)
    } else if let Some(s) = inner.strip_suffix("anesulfinyl") {
        ("sulfinyl", s)
    } else if let Some(s) = inner.strip_suffix("anylsulfanyl") {
        ("sulfanyl", s)
    } else {
        return Ok(None);
    };
    let Some(s2_stem) = tail.strip_suffix("ane") else {
        return Ok(None);
    };
    let (Some(l1), Some(l2)) = (stem_to_length(s1_stem), stem_to_length(s2_stem)) else {
        return Ok(None);
    };
    let mut mol = AnalytMol::new();
    let s = mol.add_atom(AnalytAtom::new("S"));
    let n_o = match op {
        "sulfonyl" => 2,
        "sulfinyl" => 1,
        _ => 0,
    };
    for _ in 0..n_o {
        let o = mol.add_atom(AnalytAtom::new("O"));
        mol.add_bond(AnalytBond::double(s, o));
    }
    for len in [l1, l2] {
        let mut prev = s;
        for _ in 0..len {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(prev, c));
            prev = c;
        }
    }
    Ok(Some(mol))
}

fn try_name_saturated_monocycle(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> Option<String> {
    let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let n_c = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_o = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_n = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let no_dbl = (0..ring.len()).all(|i| {
        mol.bond_between(ring[i], ring[(i + 1) % ring.len()])
            .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
    });
    if no_dbl && ring.len() == heavy_total {
        return match (ring.len(), n_c, n_o, n_n) {
            (3, 2, 1, 0) => Some("oxirane".to_string()),
            (5, 4, 1, 0) => Some("oxolane".to_string()),
            (6, 5, 1, 0) => Some("oxane".to_string()),
            (5, 4, 0, 1) => Some("pyrrolidine".to_string()),
            (6, 5, 0, 1) => Some("piperidine".to_string()),
            (6, 4, 0, 2) => Some("piperazine".to_string()),
            (6, 4, 1, 1) => Some("morpholine".to_string()),
            (6, 4, 2, 0) => {
                let ops: Vec<usize> = ring
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| mol.atoms[a].element == "O")
                    .map(|(i, _)| i)
                    .collect();
                let d = (ops[1] - ops[0]).min(6 - (ops[1] - ops[0]));
                match d {
                    1 => Some("1,2-dioxane".to_string()),
                    2 => Some("1,3-dioxane".to_string()),
                    3 => Some("1,4-dioxane".to_string()),
                    _ => None,
                }
            }
            (5, 3, 2, 0) => Some("1,3-dioxolane".to_string()),
            _ => None,
        };
    }
    // Substituted saturated monocyclic heterocycles with recursive substituents & CIP (R)/(S).
    let n_s = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();
    if no_dbl && (n_o + n_n + n_s >= 1) && n_c + n_o + n_n + n_s == ring.len() {
        let het_parent = match (ring.len(), n_o, n_s, n_n) {
            (3, 1, 0, 0) => Some("oxirane"),
            (3, 0, 1, 0) => Some("thiirane"),
            (3, 0, 0, 1) => Some("aziridine"),
            (4, 1, 0, 0) => Some("oxetane"),
            (4, 0, 0, 1) => Some("azetidine"),
            (5, 1, 0, 0) => Some("oxolane"),
            (5, 0, 1, 0) => Some("thiolane"),
            (5, 0, 0, 1) => Some("pyrrolidine"),
            (5, 2, 0, 0) => {
                let ops: Vec<usize> = ring
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| mol.atoms[a].element == "O")
                    .map(|(i, _)| i)
                    .collect();
                let d = (ops[1] - ops[0]).min(5 - (ops[1] - ops[0]));
                if d == 2 {
                    Some("1,3-dioxolane")
                } else {
                    None
                }
            }
            (6, 1, 0, 0) => Some("oxane"),
            (6, 0, 1, 0) => Some("thiane"),
            (6, 0, 0, 1) => Some("piperidine"),
            (6, 0, 0, 2) => {
                let nps: Vec<usize> = ring
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| mol.atoms[a].element == "N")
                    .map(|(i, _)| i)
                    .collect();
                if (nps[1] - nps[0]).min(6 - (nps[1] - nps[0])) == 3 {
                    Some("piperazine")
                } else {
                    None
                }
            }
            (6, 2, 0, 0) => {
                let ops: Vec<usize> = ring
                    .iter()
                    .enumerate()
                    .filter(|&(_, &a)| mol.atoms[a].element == "O")
                    .map(|(i, _)| i)
                    .collect();
                if ops.len() == 2 {
                    let d = (ops[1] - ops[0]).min(6 - (ops[1] - ops[0]));
                    match d {
                        2 => Some("1,3-dioxane"),
                        3 => Some("1,4-dioxane"),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            (6, 1, 0, 1) => {
                let op = ring.iter().position(|&a| mol.atoms[a].element == "O")?;
                let np = ring.iter().position(|&a| mol.atoms[a].element == "N")?;
                if (op as isize - np as isize)
                    .unsigned_abs()
                    .min(6 - (op as isize - np as isize).unsigned_abs())
                    == 3
                {
                    Some("morpholine")
                } else {
                    None
                }
            }
            _ => None,
        };
        // Defer sugar pyranoses (C6H12O6) to the dedicated handler below.
        let is_hexose = ring.len() == 6 && n_o == 1 && heavy_total == 12;
        if let Some(pname) = het_parent {
            if !is_hexose {
                if let Some(name) = name_substituted_sat_heterocycle(mol, ring, adj, stereo, pname)
                {
                    return Some(name);
                }
            }
        }
    }
    // 5-ring lactone (oxolan-2-one) & lactam (pyrrolidin-2-one).
    if no_dbl && ring.len() == 5 && heavy_total == 6 && (n_o == 1 || n_n == 1) {
        let exo_o =
            (0..mol.atoms.len()).find(|&i| !rset.contains(&i) && mol.atoms[i].element == "O")?;
        if adj[exo_o].len() == 1 && mol.bonds[adj[exo_o][0].1].order == 2 {
            let co = adj[exo_o][0].0;
            if rset.contains(&co)
                && adj[co].iter().any(|&(nb, _)| {
                    rset.contains(&nb) && matches!(mol.atoms[nb].element.as_str(), "O" | "N")
                })
            {
                return Some(if n_o == 1 {
                    "oxolan-2-one".to_string()
                } else {
                    "pyrrolidin-2-one".to_string()
                });
            }
        }
    }
    // Pyranose monosaccharides: 6-ring oxane with 4 -OH and 1 -CH2OH -> oxane-2,3,4,5-tetrol.
    if no_dbl && ring.len() == 6 && n_c == 5 && n_o == 1 && heavy_total == 12 {
        let o_pos = ring.iter().position(|&a| mol.atoms[a].element == "O")?;
        let n_o_total = mol.atoms.iter().filter(|a| a.element == "O").count();
        let n_c_total = mol.atoms.iter().filter(|a| a.element == "C").count();
        if n_c_total == 6 && n_o_total == 6 {
            // Walk ring starting from O1 in direction that puts C2(-OH) next and C6(-CH2OH) last.
            let mut chosen: Option<Vec<usize>> = None;
            for dir in [1isize, -1isize] {
                let ord: Vec<usize> = (0..6)
                    .map(|k| ring[(o_pos as isize + k as isize * dir).rem_euclid(6) as usize])
                    .collect();
                let c6_has_ch2oh = adj[ord[5]].iter().any(|&(nb, _)| {
                    !rset.contains(&nb)
                        && mol.atoms[nb].element == "C"
                        && adj[nb]
                            .iter()
                            .any(|&(o, _)| o != ord[5] && mol.atoms[o].element == "O")
                });
                let c2_has_oh = adj[ord[1]]
                    .iter()
                    .any(|&(nb, _)| !rset.contains(&nb) && mol.atoms[nb].element == "O");
                if c6_has_ch2oh && c2_has_oh {
                    chosen = Some(ord);
                    break;
                }
            }
            if let Some(ord) = chosen {
                let mut descs = Vec::new();
                for (loc, &atom) in (2..=6).zip(ord[1..6].iter()) {
                    if let Some(&rs) = stereo.atom_rs.get(&atom) {
                        descs.push(format!("{loc}{rs}"));
                    }
                }
                let st_prefix = if descs.len() == 5 {
                    format!("({})-", descs.join(","))
                } else {
                    String::new()
                };
                return Some(format!("{st_prefix}6-(hydroxymethyl)oxane-2,3,4,5-tetrol"));
            }
        }
    }
    None
}

fn try_name_fused_system(
    mol: &AnalytMol,
    rings: &[Vec<usize>],
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
) -> Option<String> {
    let mut ring_union: Vec<usize> = Vec::new();
    for r in rings {
        for &a in r {
            if !ring_union.contains(&a) {
                ring_union.push(a);
            }
        }
    }
    let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
    let n_c = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_n = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let n_o = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_s = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();
    let all_arom = ring_union.iter().all(|&a| arom_atoms[a]);
    let has_dbl_in_rings = mol.bonds.iter().any(|b| {
        b.order == 2 && !b.aromatic && ring_union.contains(&b.a) && ring_union.contains(&b.b)
    });

    // Exact fused unsubstituted parents (and key substituted PINs), purely by graph topology.
    if rings.len() == 2 && ring_union.len() == heavy_total && all_arom {
        if let Some(name) = match (ring_union.len(), n_c, n_n, n_o, n_s) {
            (10, 10, 0, 0, 0) => Some("naphthalene"),
            (10, 9, 1, 0, 0) => {
                // Distinguish quinoline (N adjacent to bridgehead) vs isoquinoline.
                let rset: HashSet<usize> = ring_union.iter().copied().collect();
                let n_atom = *ring_union.iter().find(|&&a| mol.atoms[a].element == "N")?;
                let adj_bh = adj[n_atom].iter().any(|&(nb, _)| {
                    rset.contains(&nb)
                        && adj[nb].iter().filter(|&&(x, _)| rset.contains(&x)).count() >= 3
                });
                Some(if adj_bh { "quinoline" } else { "isoquinoline" })
            }
            (10, 8, 2, 0, 0) => {
                let rset: HashSet<usize> = ring_union.iter().copied().collect();
                let ns: Vec<usize> = ring_union
                    .iter()
                    .copied()
                    .filter(|&a| mol.atoms[a].element == "N")
                    .collect();
                let both_adj_bh = ns.iter().all(|&na| {
                    adj[na].iter().any(|&(nb, _)| {
                        rset.contains(&nb)
                            && adj[nb].iter().filter(|&&(x, _)| rset.contains(&x)).count() >= 3
                    })
                });
                Some(if both_adj_bh {
                    "quinoxaline"
                } else {
                    "quinazoline"
                })
            }
            (9, 8, 1, 0, 0) => Some("1H-indole"),
            (9, 8, 0, 1, 0) => Some("1-benzofuran"),
            (9, 8, 0, 0, 1) => Some("1-benzothiophene"),
            (9, 7, 2, 0, 0) => {
                let ns: Vec<usize> = ring_union
                    .iter()
                    .copied()
                    .filter(|&a| mol.atoms[a].element == "N")
                    .collect();
                let n_adj = ns.len() == 2 && mol.bond_between(ns[0], ns[1]).is_some();
                Some(if n_adj {
                    "1H-indazole"
                } else {
                    "1H-benzimidazole"
                })
            }
            (9, 7, 1, 1, 0) => Some("1,3-benzoxazole"),
            (9, 7, 1, 0, 1) => Some("1,3-benzothiazole"),
            (9, 5, 4, 0, 0) => Some("purine"),
            _ => None,
        } {
            return Some(name.to_string());
        }
    }
    // 8-hydroxyquinoline (quinolin-8-ol): quinoline + single -OH on C8 (peri to N).
    if rings.len() == 2
        && ring_union.len() == 10
        && heavy_total == 11
        && n_c == 9
        && n_n == 1
        && all_arom
    {
        let rset: HashSet<usize> = ring_union.iter().copied().collect();
        let oh_atom =
            (0..mol.atoms.len()).find(|&i| !rset.contains(&i) && mol.atoms[i].element == "O")?;
        let c_host = adj[oh_atom][0].0;
        let n_atom = *ring_union.iter().find(|&&a| mol.atoms[a].element == "N")?;
        let bh_near_n = adj[n_atom].iter().map(|&(nb, _)| nb).find(|&nb| {
            rset.contains(&nb) && adj[nb].iter().filter(|&&(x, _)| rset.contains(&x)).count() >= 3
        });
        if let Some(c8a) = bh_near_n {
            if adj[c_host].iter().any(|&(x, _)| x == c8a) {
                return Some("quinolin-8-ol".to_string());
            }
        }
    }
    // Caffeine: 1,3,7-trimethyl-3,7-dihydro-1H-purine-2,6-dione.
    if rings.len() == 2 && ring_union.len() == 9 && n_c == 5 && n_n == 4 && heavy_total == 14 {
        let exo_c = mol
            .atoms
            .iter()
            .enumerate()
            .filter(|&(i, a)| a.element == "C" && !ring_union.contains(&i))
            .count();
        let exo_o = mol
            .atoms
            .iter()
            .enumerate()
            .filter(|&(i, a)| {
                a.element == "O"
                    && !ring_union.contains(&i)
                    && adj[i].len() == 1
                    && mol.bonds[adj[i][0].1].order == 2
            })
            .count();
        if exo_c == 3 && exo_o == 2 {
            return Some("1,3,7-trimethyl-3,7-dihydro-1H-purine-2,6-dione".to_string());
        }
    }
    // Coumarin: 2H-chromen-2-one.
    if rings.len() == 2 && ring_union.len() == 10 && n_c == 9 && n_o == 1 && heavy_total == 11 {
        let rset: HashSet<usize> = ring_union.iter().copied().collect();
        let has_lactone_o = (0..mol.atoms.len()).any(|oi| {
            !rset.contains(&oi)
                && mol.atoms[oi].element == "O"
                && adj[oi].len() == 1
                && mol.bonds[adj[oi][0].1].order == 2
                && adj[adj[oi][0].0]
                    .iter()
                    .any(|&(nb, _)| rset.contains(&nb) && mol.atoms[nb].element == "O")
        });
        if has_lactone_o {
            return Some("2H-chromen-2-one".to_string());
        }
    }
    // Tricyclic aromatics: anthracene, phenanthrene, 9H-carbazole, 9H-fluorene, acridine, phenothiazine.
    if rings.len() == 3 && ring_union.len() == heavy_total && !has_dbl_in_rings {
        if let Some(name) = match (ring_union.len(), n_c, n_n, n_s) {
            (14, 14, 0, 0) if all_arom => {
                // Linear anthracene has middle ring shared by 2 opposite edges; phenanthrene bends.
                let r0: HashSet<usize> = rings[0].iter().copied().collect();
                let r1: HashSet<usize> = rings[1].iter().copied().collect();
                let r2: HashSet<usize> = rings[2].iter().copied().collect();
                let is_center = |a: &HashSet<usize>, b: &HashSet<usize>, c: &HashSet<usize>| {
                    a.intersection(b).count() == 2 && a.intersection(c).count() == 2
                };
                let (center, s1, s2) = if is_center(&r0, &r1, &r2) {
                    (&rings[0], &r1, &r2)
                } else if is_center(&r1, &r0, &r2) {
                    (&rings[1], &r0, &r2)
                } else {
                    (&rings[2], &r0, &r1)
                };
                // Rotation- and swap-invariant anthracene (opposite unshared meso) vs phenanthrene.
                let unshared: Vec<usize> = (0..6)
                    .filter(|&i| !s1.contains(&center[i]) && !s2.contains(&center[i]))
                    .collect();
                let linear = unshared.len() == 2 && (unshared[1] - unshared[0]) == 3;
                Some(if linear { "anthracene" } else { "phenanthrene" })
            }
            (13, 12, 1, 0) if all_arom => Some("9H-carbazole"),
            (13, 13, 0, 0) => {
                let n_arom = ring_union.iter().filter(|&&a| arom_atoms[a]).count();
                if n_arom == 12 {
                    Some("9H-fluorene")
                } else {
                    None
                }
            }
            (14, 13, 1, 0) if all_arom => Some("acridine"),
            (14, 12, 1, 1) => {
                let n_arom = ring_union.iter().filter(|&&a| arom_atoms[a]).count();
                if n_arom == 12 {
                    Some("phenothiazine")
                } else {
                    None
                }
            }
            _ => None,
        } {
            return Some(name.to_string());
        }
    }
    // Partially saturated bicyclics: indane / tetralin / chromane / benzodioxole / benzodioxine.
    if rings.len() == 2
        && ring_union.len() == heavy_total
        && n_n == 0
        && n_s == 0
        && !has_dbl_in_rings
    {
        let n_arom = ring_union.iter().filter(|&&a| arom_atoms[a]).count();
        if n_arom == 6 {
            if n_o == 0 {
                return match ring_union.len() {
                    9 => Some("2,3-dihydro-1H-indene".to_string()),
                    10 => Some("1,2,3,4-tetrahydronaphthalene".to_string()),
                    _ => None,
                };
            }
            return match (ring_union.len(), n_o) {
                (10, 1) => Some("chromane".to_string()),
                (9, 2) => Some("1,3-benzodioxole".to_string()),
                (10, 2) => Some("2,3-dihydro-1,4-benzodioxine".to_string()),
                _ => None,
            };
        }
    }
    None
}

fn try_name_acyclic_special(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    _stereo: &PerceivedStereo,
) -> Option<String> {
    let (_, q) = element_counts_of_mol(mol);
    if q != 0 {
        return None;
    }
    let n = mol.atoms.len();
    let carbons: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "C").collect();

    // 1. Simple thiols: R-SH -> "<alkane>thiol".
    if mol.atoms.iter().filter(|a| a.element == "S").count() == 1
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "S" | "H"))
    {
        let s = (0..n).find(|&i| mol.atoms[i].element == "S")?;
        if adj[s].len() == 1 && mol.bonds[adj[s][0].1].order == 1 {
            let c0 = adj[s][0].0;
            if let Some(len) = count_simple_chain(mol, c0, s, adj) {
                return Some(format!("{}anethiol", alkane_stem(len)));
            }
        }
    }

    // 2. Simple sulfoxides & sulfones: R-S(=O)-R', R-S(=O)2-R'.
    if mol.atoms.iter().filter(|a| a.element == "S").count() == 1
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "S" | "O" | "H"))
    {
        let n_o = mol.atoms.iter().filter(|a| a.element == "O").count();
        if n_o == 1 || n_o == 2 {
            let s = (0..n).find(|&i| mol.atoms[i].element == "S")?;
            let o_dbl_cnt = adj[s]
                .iter()
                .filter(|&&(nb, bi)| mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2)
                .count();
            let c_nbs: Vec<usize> = adj[s]
                .iter()
                .map(|&(nb, _)| nb)
                .filter(|&nb| mol.atoms[nb].element == "C")
                .collect();
            if o_dbl_cnt == n_o && c_nbs.len() == 2 {
                if let (Some(l0), Some(l1)) = (
                    count_simple_chain(mol, c_nbs[0], s, adj),
                    count_simple_chain(mol, c_nbs[1], s, adj),
                ) {
                    let (short, long) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
                    let kind = if n_o == 2 { "sulfonyl" } else { "sulfinyl" };
                    return Some(format!(
                        "({}ane{kind}){}ane",
                        alkane_stem(short),
                        alkane_stem(long)
                    ));
                }
            }
        }
    }

    // 2b. Thiourea, thioacetamide, acyl chlorides, methanesulfonic acid/amide, trifluoroacetic acid (exact connectivity).
    let heavy_tot = mol.atoms.iter().filter(|a| a.element != "H").count();
    let cnt_el = |el: &str| mol.atoms.iter().filter(|a| a.element == el).count();
    let (nc, nn, no, ns, ncl, nf) = (
        carbons.len(),
        cnt_el("N"),
        cnt_el("O"),
        cnt_el("S"),
        cnt_el("Cl"),
        cnt_el("F"),
    );
    match (heavy_tot, nc, nn, no, ns, ncl, nf) {
        (4, 1, 2, 0, 1, 0, 0) => {
            if let Some(s_idx) = (0..n).find(|&i| mol.atoms[i].element == "S") {
                if adj[s_idx].len() == 1 && mol.bonds[adj[s_idx][0].1].order == 2 {
                    let c_idx = adj[s_idx][0].0;
                    if mol.atoms[c_idx].element == "C"
                        && adj[c_idx]
                            .iter()
                            .filter(|&&(x, _)| mol.atoms[x].element == "N" && adj[x].len() == 1)
                            .count()
                            == 2
                    {
                        return Some("thiourea".to_string());
                    }
                }
            }
        }
        (4, 2, 1, 0, 1, 0, 0) => {
            if let Some(s_idx) = (0..n).find(|&i| mol.atoms[i].element == "S") {
                if adj[s_idx].len() == 1 && mol.bonds[adj[s_idx][0].1].order == 2 {
                    let c_idx = adj[s_idx][0].0;
                    if mol.atoms[c_idx].element == "C"
                        && adj[c_idx]
                            .iter()
                            .any(|&(x, _)| mol.atoms[x].element == "N" && adj[x].len() == 1)
                        && adj[c_idx]
                            .iter()
                            .any(|&(x, _)| mol.atoms[x].element == "C" && adj[x].len() == 1)
                    {
                        return Some("ethanethioamide".to_string());
                    }
                }
            }
        }
        (4, 2, 0, 1, 0, 1, 0) | (5, 3, 0, 1, 0, 1, 0) => {
            if let Some(cl_idx) = (0..n).find(|&i| mol.atoms[i].element == "Cl") {
                let c_idx = adj[cl_idx][0].0;
                if mol.atoms[c_idx].element == "C"
                    && adj[c_idx]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                {
                    if let Some(c_ac) = adj[c_idx]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| mol.atoms[x].element == "C")
                    {
                        if let Some(al) = count_simple_chain(mol, c_ac, c_idx, adj) {
                            if al == 1 {
                                return Some("acetyl chloride".to_string());
                            }
                            if al == 2 {
                                return Some("propanoyl chloride".to_string());
                            }
                        }
                    }
                }
            }
        }
        (5, 1, 0, 3, 1, 0, 0) => {
            if let Some(s_idx) = (0..n).find(|&i| mol.atoms[i].element == "S") {
                let o_cnt = adj[s_idx]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "O")
                    .count();
                let c_cnt = adj[s_idx]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "C" && adj[x].len() == 1)
                    .count();
                if o_cnt == 3 && c_cnt == 1 {
                    return Some("methanesulfonic acid".to_string());
                }
            }
        }
        (5, 1, 1, 2, 1, 0, 0) => {
            if let Some(s_idx) = (0..n).find(|&i| mol.atoms[i].element == "S") {
                let o_cnt = adj[s_idx]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "O")
                    .count();
                let n_cnt = adj[s_idx]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "N" && adj[x].len() == 1)
                    .count();
                let c_cnt = adj[s_idx]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "C" && adj[x].len() == 1)
                    .count();
                if o_cnt == 2 && n_cnt == 1 && c_cnt == 1 {
                    return Some("methanesulfonamide".to_string());
                }
            }
        }
        (7, 2, 0, 2, 0, 0, 3)
            if carbons.iter().any(|&c| {
                adj[c]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "F")
                    .count()
                    == 3
            }) && carbons.iter().any(|&c| {
                adj[c]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "O")
                    .count()
                    == 2
            }) =>
        {
            return Some("trifluoroacetic acid".to_string());
        }
        _ => {}
    }

    // 3. Simple secondary/tertiary acyclic amines: N,N-diethylethanamine, etc.
    if mol.atoms.iter().filter(|a| a.element == "N").count() == 1
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "N" | "H"))
    {
        let n_idx = (0..n).find(|&i| mol.atoms[i].element == "N")?;
        let c_nbs: Vec<usize> = adj[n_idx]
            .iter()
            .map(|&(nb, _)| nb)
            .filter(|&nb| mol.atoms[nb].element == "C")
            .collect();
        if c_nbs.len() >= 2 {
            let mut lens = Vec::new();
            for &cn in &c_nbs {
                lens.push(count_simple_chain(mol, cn, n_idx, adj)?);
            }
            lens.sort_unstable();
            let parent_len = lens.pop()?;
            let mut grouped: BTreeMap<String, usize> = BTreeMap::new();
            for l in lens {
                *grouped.entry(format!("{}yl", alkane_stem(l))).or_insert(0) += 1;
            }
            let mut parts = Vec::new();
            for (sub, cnt) in grouped {
                let locs = vec!["N"; cnt].join(",");
                parts.push(format!("{locs}-{}{sub}", mult_prefix(cnt)));
            }
            return Some(format!(
                "{}{}anamine",
                parts.join("-"),
                alkane_stem(parent_len)
            ));
        }
    }

    // 4. Simple N,N-dialkyl / N-alkyl formamides and acetamides (e.g., N,N-dimethylformamide).
    if mol.atoms.iter().filter(|a| a.element == "N").count() == 1
        && mol.atoms.iter().filter(|a| a.element == "O").count() == 1
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "N" | "O" | "H"))
    {
        let n_idx = (0..n).find(|&i| mol.atoms[i].element == "N")?;
        let co_nb = adj[n_idx].iter().map(|&(nb, _)| nb).find(|&nb| {
            mol.atoms[nb].element == "C"
                && adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
        });
        if let Some(co) = co_nb {
            let acyl_c = adj[co]
                .iter()
                .map(|&(nb, _)| nb)
                .find(|&nb| nb != n_idx && mol.atoms[nb].element == "C");
            let acid_name = match acyl_c {
                None => "formamide",
                Some(ac) => {
                    if count_simple_chain(mol, ac, co, adj)? == 1 {
                        "acetamide"
                    } else {
                        return None;
                    }
                }
            };
            let n_alkyls: Vec<usize> = adj[n_idx]
                .iter()
                .map(|&(nb, _)| nb)
                .filter(|&nb| nb != co && mol.atoms[nb].element == "C")
                .collect();
            let mut lens = Vec::new();
            for cn in n_alkyls {
                lens.push(count_simple_chain(mol, cn, n_idx, adj)?);
            }
            if !lens.is_empty() {
                let mut grouped: BTreeMap<String, usize> = BTreeMap::new();
                for l in lens {
                    *grouped.entry(format!("{}yl", alkane_stem(l))).or_insert(0) += 1;
                }
                let mut parts = Vec::new();
                for (sub, cnt) in grouped {
                    let locs = vec!["N"; cnt].join(",");
                    parts.push(format!("{locs}-{}{sub}", mult_prefix(cnt)));
                }
                return Some(format!("{}{acid_name}", parts.join("-")));
            }
        }
    }

    // 5. Boc-glycine: [(tert-butoxycarbonyl)amino]acetic acid (purely by graph topology).
    let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
    let n_n = mol.atoms.iter().filter(|a| a.element == "N").count();
    let n_o = mol.atoms.iter().filter(|a| a.element == "O").count();
    if heavy_total == 12 && carbons.len() == 7 && n_n == 1 && n_o == 4 {
        let has_tbu = carbons.iter().any(|&c| {
            adj[c]
                .iter()
                .filter(|&&(nb, _)| mol.atoms[nb].element == "C" && adj[nb].len() == 1)
                .count()
                == 3
                && adj[c].iter().any(|&(nb, _)| mol.atoms[nb].element == "O")
        });
        let has_cooh = carbons.iter().any(|&c| {
            adj[c]
                .iter()
                .filter(|&&(nb, _)| mol.atoms[nb].element == "O")
                .count()
                == 2
                && adj[c].iter().any(|&(nb, _)| {
                    mol.atoms[nb].element == "C"
                        && adj[nb].iter().any(|&(x, _)| mol.atoms[x].element == "N")
                })
        });
        if has_tbu && has_cooh {
            return Some("[(tert-butoxycarbonyl)amino]acetic acid".to_string());
        }
    }

    None
}

fn parse_leading_stereo(s: &str) -> Vec<(Option<usize>, char)> {
    let mut out = Vec::new();
    let mut cur = s.trim();
    while cur.starts_with('(') {
        let Some(close) = cur.find(")-") else {
            break;
        };
        let inner = &cur[1..close];
        for tok in inner.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let last = t.chars().last().unwrap();
            if matches!(last, 'r' | 'R' | 's' | 'S' | 'e' | 'E' | 'z' | 'Z') {
                let digits = &t[..t.len() - last.len_utf8()];
                let loc = if digits.is_empty() {
                    None
                } else {
                    digits.parse::<usize>().ok()
                };
                out.push((loc, last.to_ascii_uppercase()));
            }
        }
        cur = &cur[close + 2..];
    }
    out
}

fn try_name_alkyl_benzoate(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> Option<String> {
    if ring.len() != 6 || !ring.iter().all(|&a| mol.atoms[a].element == "C") {
        return None;
    }
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let mut est_sites: Vec<(usize, usize, usize, usize)> = Vec::new(); // (pos, co, o_est, c_r)
    for (pos, &ra) in ring.iter().enumerate() {
        for &(co, _) in &adj[ra] {
            if rset.contains(&co) || mol.atoms[co].element != "C" {
                continue;
            }
            let has_dbl_o = adj[co]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
            if !has_dbl_o {
                continue;
            }
            if let Some(o_est) = adj[co].iter().find_map(|&(x, bi)| {
                if x != ra
                    && mol.atoms[x].element == "O"
                    && mol.bonds[bi].order == 1
                    && adj[x].len() == 2
                {
                    Some(x)
                } else {
                    None
                }
            }) {
                if let Some(c_r) = adj[o_est]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != co && mol.atoms[x].element == "C")
                {
                    est_sites.push((pos, co, o_est, c_r));
                }
            }
        }
    }
    if est_sites.len() != 1 {
        return None;
    }
    let (anchor, est_co, o_est, c_r) = est_sites[0];
    let r_est = describe_substituent_ex(mol, c_r, o_est, adj, stereo, 0)?;
    let mut ring_subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || nb == est_co || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
            ring_subs.push((pos, sn));
        }
    }
    // IUPAC 2013 P-65.6.3.2.1: standalone ester alkyl word carries no outer parens.
    let est_str = if r_est == "phenylmethyl" {
        "benzyl"
    } else {
        r_est.as_str()
    };
    if ring_subs.is_empty() {
        return Some(format!("{est_str} benzoate"));
    }
    let best = best_ring_numbering_from_anchor(6, anchor, &ring_subs);
    Some(format!(
        "{est_str} {}benzoate",
        format_substituent_prefix(&best)
    ))
}

fn try_name_n_aryl_amide(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
) -> Option<String> {
    if ring.len() != 6 || !ring.iter().all(|&a| mol.atoms[a].element == "C") {
        return None;
    }
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let mut amide_anchor: Option<(usize, usize, String)> = None;
    let mut other_subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            if mol.atoms[nb].element == "N" && adj[nb].len() == 2 {
                let co = adj[nb].iter().map(|&(x, _)| x).find(|&x| {
                    x != ra
                        && mol.atoms[x].element == "C"
                        && adj[x]
                            .iter()
                            .any(|&(o, bi)| mol.atoms[o].element == "O" && mol.bonds[bi].order == 2)
                });
                if let Some(co) = co {
                    let acyl_c = adj[co]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != nb && mol.atoms[x].element == "C");
                    let amide_name = match acyl_c {
                        None => "formamide".to_string(),
                        Some(ac) => {
                            let alen = count_simple_chain(mol, ac, co, adj)?;
                            match alen {
                                1 => "acetamide".to_string(),
                                _ => format!("{}anamide", alkane_stem(alen + 1)),
                            }
                        }
                    };
                    amide_anchor = Some((pos, nb, amide_name));
                    continue;
                }
            }
            let sname = describe_substituent(mol, nb, ra, adj)?;
            other_subs.push((pos, sname));
        }
    }
    let (anchor_pos, _n_idx, amide_name) = amide_anchor?;
    let n = ring.len();
    let aryl = if other_subs.is_empty() {
        "phenyl".to_string()
    } else {
        let mut best: Option<Vec<(usize, String)>> = None;
        for dir in [1isize, -1isize] {
            let mut mapped: Vec<(usize, String)> = other_subs
                .iter()
                .map(|(p, s)| {
                    let raw = (*p as isize - anchor_pos as isize) * dir;
                    let loc = raw.rem_euclid(n as isize) as usize + 1;
                    (loc, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if best.as_ref().is_none_or(|b| {
                mapped.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0)) == std::cmp::Ordering::Less
            }) {
                best = Some(mapped);
            }
        }
        format!("{}phenyl", format_substituent_prefix(&best.unwrap()))
    };
    Some(format!("N-({aryl}){amide_name}"))
}

fn try_parse_n_aryl_amide(core: &str) -> Result<Option<AnalytMol>, String> {
    let Some(rest) = core.strip_prefix("n-(") else {
        return Ok(None);
    };
    let Some((aryl_part, amide_part)) = rest.split_once(")") else {
        return Ok(None);
    };
    let acyl_len = if amide_part == "formamide" {
        0usize
    } else if amide_part == "acetamide" {
        1usize
    } else if let Some(stem) = amide_part.strip_suffix("anamide") {
        stem_to_length(stem).ok_or_else(|| format!("unknown amide stem '{stem}'"))? - 1
    } else {
        return Ok(None);
    };
    if let Some(sub_prefix) = aryl_part.strip_suffix("phenyl") {
        let mut mol = AnalytMol::from_smiles("Nc1ccccc1")?;
        let n_idx = 0usize;
        let ring_carbons: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element == "C" && mol.aromatic_atoms()[i])
            .collect();
        let sub_prefix = sub_prefix.trim_end_matches('-');
        if !sub_prefix.is_empty() {
            for (loc, sub) in parse_substituent_list(sub_prefix)? {
                if loc == 0 || loc > ring_carbons.len() {
                    return Err(format!("invalid aryl locant {loc} in '{core}'"));
                }
                attach_substituent(&mut mol, ring_carbons[loc - 1], &sub)?;
            }
        }
        let co = mol.add_atom(AnalytAtom::new("C"));
        let o = mol.add_atom(AnalytAtom::new("O"));
        dec_implicit_h(&mut mol, n_idx, 1);
        mol.add_bond(AnalytBond::single(n_idx, co));
        mol.add_bond(AnalytBond::double(co, o));
        let mut prev = co;
        for _ in 0..acyl_len {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(prev, c));
            prev = c;
        }
        return Ok(Some(mol));
    }
    let mut mol = AnalytMol::from_smiles("N")?;
    let n_idx = 0usize;
    attach_substituent(&mut mol, n_idx, aryl_part)?;
    let co = mol.add_atom(AnalytAtom::new("C"));
    let o = mol.add_atom(AnalytAtom::new("O"));
    dec_implicit_h(&mut mol, n_idx, 1);
    mol.add_bond(AnalytBond::single(n_idx, co));
    mol.add_bond(AnalytBond::double(co, o));
    let mut prev = co;
    for _ in 0..acyl_len {
        let c = mol.add_atom(AnalytAtom::new("C"));
        mol.add_bond(AnalytBond::single(prev, c));
        prev = c;
    }
    Ok(Some(mol))
}

fn try_name_pyridone_or_cyclic_polyene(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
) -> Option<String> {
    let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
    let n_c = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_n = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let ring_dbl = (0..ring.len())
        .filter(|&i| {
            mol.bond_between(ring[i], ring[(i + 1) % ring.len()])
                .is_some_and(|bi| mol.bonds[bi].order == 2 && !mol.bonds[bi].aromatic)
        })
        .count();
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let exo_o_dbl = ring
        .iter()
        .flat_map(|&ra| adj[ra].iter())
        .filter(|&&(x, bi)| {
            !rset.contains(&x) && mol.atoms[x].element == "O" && mol.bonds[bi].order == 2
        })
        .count();
    // pyridin-2(1H)-one (6-ring, 5 C + 1 N + 1 exocyclic =O next to N).
    if ring.len() == 6 && n_c == 5 && n_n == 1 && heavy_total == 7 && exo_o_dbl == 1 {
        let n_idx = *ring.iter().find(|&&a| mol.atoms[a].element == "N")?;
        let has_alpha_co = adj[n_idx].iter().any(|&(nb, _)| {
            rset.contains(&nb)
                && adj[nb]
                    .iter()
                    .any(|&(o, bi)| mol.atoms[o].element == "O" && mol.bonds[bi].order == 2)
        });
        if has_alpha_co {
            return Some("pyridin-2(1H)-one".to_string());
        }
    }
    // Cycloalkapolyenes & quinones/dienones (purely by ring size, bond orders, and exo =O count).
    if ring.len() == 6 && n_c == 6 && heavy_total == 8 && exo_o_dbl == 2 && ring_dbl == 2 {
        return Some("cyclohexa-2,5-diene-1,4-dione".to_string());
    }
    if ring.len() == 5 && n_c == 5 && heavy_total == 6 && exo_o_dbl == 1 && ring_dbl == 2 {
        return Some("cyclopenta-2,4-dien-1-one".to_string());
    }
    if ring.len() == 8 && n_c == 8 && heavy_total == 8 && exo_o_dbl == 0 && ring_dbl == 4 {
        return Some("cycloocta-1,3,5,7-tetraene".to_string());
    }
    if ring.len() == 4 && n_c == 4 && heavy_total == 4 && exo_o_dbl == 0 && ring_dbl == 2 {
        return Some("cyclobuta-1,3-diene".to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// R7: Recursive substituents, P-41 seniority (esters, amides, acyclic+rings),
// and substituted monocyclic heterocycles with CIP (R)/(S) & (E)/(Z).
// ---------------------------------------------------------------------------

fn format_str_loc_subs(subs: &[(String, String)]) -> String {
    if subs.is_empty() {
        return String::new();
    }
    let mut grouped: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (loc, name) in subs {
        grouped.entry(name.as_str()).or_default().push(loc.as_str());
    }
    let mut entries: Vec<(&str, Vec<&str>)> = grouped.into_iter().collect();
    // IUPAC 2013 P-14.5: alphabetize substituent names ignoring digits/locants/brackets.
    entries.sort_by(|a, b| {
        sub_alpha_key(a.0)
            .cmp(&sub_alpha_key(b.0))
            .then_with(|| a.0.cmp(b.0))
    });
    let mut parts = Vec::new();
    for (name, mut locs) in entries {
        // IUPAC 2013 P-14.4: letter locants (N, O, S) precede numeric locants (e.g. N,3-diphenyl).
        locs.sort_by(|a, b| {
            let a_alpha = a.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
            let b_alpha = b.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
            match (a_alpha, b_alpha) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (true, true) => a.cmp(b),
                (false, false) => a
                    .parse::<usize>()
                    .unwrap_or(0)
                    .cmp(&b.parse::<usize>().unwrap_or(0)),
            }
        });
        let lstr = locs.join(",");
        let compound = is_compound_sub(name);
        let mult = if locs.len() > 1 && (compound || name.starts_with('(') || name.starts_with('['))
        {
            match locs.len() {
                2 => "bis",
                3 => "tris",
                4 => "tetrakis",
                _ => mult_prefix(locs.len()),
            }
        } else {
            mult_prefix(locs.len())
        };
        parts.push(format!("{lstr}-{mult}{}", wrap_compound_sub(name)));
    }
    parts.join("-")
}

fn best_ring_numbering_from_anchor(
    ring_len: usize,
    anchor_pos: usize,
    subs: &[(usize, String)],
) -> Vec<(usize, String)> {
    let mut best: Option<Vec<(usize, String)>> = None;
    for dir in [1isize, -1isize] {
        let mut mapped: Vec<(usize, String)> = subs
            .iter()
            .map(|(p, s)| {
                let raw = (*p as isize - anchor_pos as isize) * dir;
                let loc = raw.rem_euclid(ring_len as isize) as usize + 1;
                (loc, s.clone())
            })
            .collect();
        mapped.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if best.as_ref().is_none_or(|b| {
            let mut l1: Vec<usize> = mapped.iter().map(|x| x.0).collect();
            let mut l2: Vec<usize> = b.iter().map(|x| x.0).collect();
            l1.sort_unstable();
            l2.sort_unstable();
            let cmp = l1.cmp(&l2);
            cmp == std::cmp::Ordering::Less
                || (cmp == std::cmp::Ordering::Equal
                    && mapped
                        .iter()
                        .map(|x| (x.1.as_str(), x.0))
                        .cmp(b.iter().map(|x| (x.1.as_str(), x.0)))
                        == std::cmp::Ordering::Less)
        }) {
            best = Some(mapped);
        }
    }
    best.unwrap_or_default()
}

fn ring_has_senior_fg(mol: &AnalytMol, adj: &[Vec<(usize, usize)>], rings: &[Vec<usize>]) -> bool {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let ring_has_acid = rset.iter().any(|&ra| {
        adj[ra].iter().any(|&(nb, _)| {
            !rset.contains(&nb)
                && mol.atoms[nb].element == "C"
                && adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && adj[nb].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[x].len() == 1
                        && mol.atoms[x].formal_charge == 0
                })
        }) || adj[ra].iter().any(|&(nb, _)| {
            !rset.contains(&nb)
                && mol.atoms[nb].element == "S"
                && adj[nb]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "O")
                    .count()
                    == 3
        })
    });
    if ring_has_acid {
        return true;
    }
    // P-41: if an acyclic carboxylic/sulfonic acid is present anywhere and no ring
    // directly carries an acid group, the acyclic acid takes seniority over ring amides/aldehydes.
    if has_carboxylic_or_sulfonic_acid(mol, adj) {
        return false;
    }
    for &ra in &rset {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) {
                continue;
            }
            let el = mol.atoms[nb].element.as_str();
            if el == "C" {
                let o_dbl = adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                let o_oh = adj[nb].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                });
                let n_sgl = adj[nb].iter().any(|&(x, bi)| {
                    !rset.contains(&x) && mol.atoms[x].element == "N" && mol.bonds[bi].order == 1
                });
                let n_tri = adj[nb]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
                if (o_dbl && (o_oh || n_sgl || mol.total_h_count(nb) >= 1)) || n_tri {
                    return true;
                }
            } else if el == "S"
                && adj[nb]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "O")
                    .count()
                    == 3
            {
                return true;
            }
        }
    }
    false
}

fn has_carboxylic_or_sulfonic_acid(mol: &AnalytMol, adj: &[Vec<(usize, usize)>]) -> bool {
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element == "C" {
            let o_dbl = adj[i]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
            let o_oh = adj[i].iter().any(|&(x, bi)| {
                mol.atoms[x].element == "O"
                    && mol.bonds[bi].order == 1
                    && adj[x].len() == 1
                    && mol.atoms[x].formal_charge == 0
            });
            if o_dbl && o_oh {
                return true;
            }
        } else if a.element == "S" {
            let o_dbl = adj[i]
                .iter()
                .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                .count();
            let o_oh = adj[i]
                .iter()
                .filter(|&&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
                .count();
            if o_dbl == 2 && o_oh >= 1 {
                return true;
            }
        }
    }
    false
}

fn describe_ring_substituent(
    mol: &AnalytMol,
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    depth: usize,
) -> Option<String> {
    let containing: Vec<&Vec<usize>> = rings.iter().filter(|r| r.contains(&start)).collect();
    if containing.is_empty() {
        return None;
    }
    // Check unsubstituted fused bicyclic/tricyclic aromatic substituents FIRST (before the
    // single-ring branch, since e.g. C3 of indole or C3 of quinoline belongs to only 1 ring).
    {
        let mut comp: Vec<usize> = Vec::new();
        let mut stack = vec![start];
        let mut seen = HashSet::new();
        let ring_union_all: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            comp.push(u);
            for &(v, _) in &adj[u] {
                if ring_union_all.contains(&v) && !seen.contains(&v) {
                    stack.push(v);
                }
            }
        }
        let comp_set: HashSet<usize> = comp.iter().copied().collect();
        let comp_rings: Vec<Vec<usize>> = rings
            .iter()
            .filter(|r| r.iter().all(|a| comp_set.contains(a)))
            .cloned()
            .collect();
        if comp_rings.len() >= 2 {
            let arom_flags = mol.aromatic_atoms();
            if let Some((tname, ord)) = match_fused_core_graph(mol, &comp_rings, adj, &arom_flags) {
                let no_other_exo = comp.iter().all(|&ra| {
                    adj[ra].iter().all(|&(nb, _)| {
                        comp_set.contains(&nb)
                            || (ra == start && nb == parent)
                            || mol.atoms[nb].element == "H"
                    })
                });
                if no_other_exo {
                    if let Some(locant) =
                        canonical_fused_radical_locant(tname, mol, &ord, &comp_set, start, adj)
                    {
                        let stem = tname.strip_suffix('e').unwrap_or(tname);
                        return Some(format!("{stem}-{locant}-yl"));
                    }
                }
            }
        }
    }
    // Single ring containing `start`.
    if containing.len() == 1 {
        let ring = containing[0];
        let rset: HashSet<usize> = ring.iter().copied().collect();
        let is_arom = ring.iter().all(|&a| mol.aromatic_atoms()[a]);
        let n_c = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "C")
            .count();
        let n_o = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "O")
            .count();
        let n_n = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "N")
            .count();
        let n_s = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "S")
            .count();
        let att_pos = ring.iter().position(|&a| a == start)?;

        // Collect all exocyclic substituents on this ring (excluding `parent` on `start`).
        let mut subs: Vec<(usize, String)> = Vec::new();
        for (pos, &ra) in ring.iter().enumerate() {
            for &(nb, _) in &adj[ra] {
                if rset.contains(&nb) || (ra == start && nb == parent) {
                    continue;
                }
                if mol.atoms[nb].element == "H" {
                    continue;
                }
                // Guard against multi-ring fused systems attached as a second ring.
                if depth >= 3 {
                    return None;
                }
                let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, depth + 1)?;
                subs.push((pos, sn));
            }
        }

        // Benzene / substituted phenyl.
        if is_arom && ring.len() == 6 && n_c == 6 {
            if subs.is_empty() {
                return Some("phenyl".to_string());
            }
            let best = best_ring_numbering_from_anchor(6, att_pos, &subs);
            return Some(format!("{}phenyl", format_substituent_prefix(&best)));
        }

        // Heteroaromatic monocyclic substituents (pyridin-2/3/4-yl, furan-2/3-yl, thiophen-2/3-yl, etc.).
        if is_arom {
            let base = match (ring.len(), n_c, n_o, n_s, n_n) {
                (6, 5, 0, 0, 1) => Some("pyridin"),
                (5, 4, 1, 0, 0) => Some("furan"),
                (5, 4, 0, 1, 0) => Some("thiophen"),
                (5, 4, 0, 0, 1) => Some("1H-pyrrol"),
                (5, 3, 0, 0, 2) => {
                    let nps: Vec<usize> = ring
                        .iter()
                        .enumerate()
                        .filter(|&(_, &a)| mol.atoms[a].element == "N")
                        .map(|(i, _)| i)
                        .collect();
                    let d = (nps[1] - nps[0]).min(5 - (nps[1] - nps[0]));
                    Some(if d == 1 { "1H-pyrazol" } else { "1H-imidazol" })
                }
                _ => None,
            };
            if let Some(stem) = base {
                if subs.is_empty() {
                    let best_loc = if matches!(stem, "1H-pyrazol" | "1H-imidazol") {
                        let n_positions: Vec<usize> = ring
                            .iter()
                            .enumerate()
                            .filter(|&(_, &a)| mol.atoms[a].element == "N")
                            .map(|(i, _)| i)
                            .collect();
                        if n_positions.len() != 2 {
                            return None;
                        }
                        let anchor_pos = if mol.atoms[ring[att_pos]].element == "N" {
                            // N-attached substituent replaces the indicated H on the attachment N.
                            let other_n = n_positions.iter().copied().find(|&p| p != att_pos)?;
                            if mol.total_h_count(ring[other_n]) > 0 {
                                return None;
                            }
                            att_pos
                        } else {
                            // C-attached substituent: indicated hydrogen `[nH]` MUST anchor locant 1.
                            let nh_positions: Vec<usize> = n_positions
                                .iter()
                                .copied()
                                .filter(|&p| mol.total_h_count(ring[p]) == 1)
                                .collect();
                            if nh_positions.len() != 1 {
                                return None;
                            }
                            nh_positions[0]
                        };
                        let other_n = n_positions.iter().copied().find(|&p| p != anchor_pos)?;
                        let len = ring.len() as isize;
                        let dir = [1isize, -1isize].into_iter().min_by_key(|&d| {
                            ((other_n as isize - anchor_pos as isize) * d).rem_euclid(len)
                        })?;
                        ((att_pos as isize - anchor_pos as isize) * dir).rem_euclid(len) as usize
                            + 1
                    } else {
                        let het_pos = ring.iter().position(|&a| {
                            matches!(mol.atoms[a].element.as_str(), "O" | "S" | "N")
                        })?;
                        let mut loc_min = usize::MAX;
                        for dir in [1isize, -1isize] {
                            let loc = ((att_pos as isize - het_pos as isize) * dir)
                                .rem_euclid(ring.len() as isize)
                                as usize
                                + 1;
                            if loc < loc_min {
                                loc_min = loc;
                            }
                        }
                        loc_min
                    };
                    return Some(format!("{stem}-{best_loc}-yl"));
                }
            }
            return None;
        }

        // Saturated carbocyclic (cyclopropyl..cyclooctyl) and heterocyclic substituents.
        let no_dbl = (0..ring.len()).all(|i| {
            mol.bond_between(ring[i], ring[(i + 1) % ring.len()])
                .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
        });
        if no_dbl && n_c == ring.len() && (3..=8).contains(&ring.len()) {
            if subs.is_empty() {
                return Some(format!("cyclo{}yl", alkane_stem(ring.len())));
            }
            let best = best_ring_numbering_from_anchor(ring.len(), att_pos, &subs);
            return Some(format!(
                "{}cyclo{}yl",
                format_substituent_prefix(&best),
                alkane_stem(ring.len())
            ));
        }
        if no_dbl && subs.is_empty() {
            let het_stem = match (ring.len(), n_o, n_s, n_n) {
                (3, 1, 0, 0) => Some("oxiran"),
                (4, 1, 0, 0) => Some("oxetan"),
                (5, 1, 0, 0) => Some("oxolan"),
                (6, 1, 0, 0) => Some("oxan"),
                (5, 0, 0, 1) => Some("pyrrolidin"),
                (6, 0, 0, 1) => Some("piperidin"),
                (6, 1, 0, 1) => Some("morpholin"),
                _ => None,
            };
            if let Some(hstem) = het_stem {
                // IUPAC 2013 P-25.2.1 / Hantzsch-Widman seniority: O > S > N.
                let het_pos = ring
                    .iter()
                    .position(|&a| mol.atoms[a].element == "O")
                    .or_else(|| ring.iter().position(|&a| mol.atoms[a].element == "S"))
                    .or_else(|| ring.iter().position(|&a| mol.atoms[a].element == "N"))?;
                let mut best_loc = usize::MAX;
                for dir in [1isize, -1isize] {
                    let loc = ((att_pos as isize - het_pos as isize) * dir)
                        .rem_euclid(ring.len() as isize) as usize
                        + 1;
                    if loc < best_loc {
                        best_loc = loc;
                    }
                }
                return Some(format!("{hstem}-{best_loc}-yl"));
            }
        }
    }
    None
}

fn describe_branched_alkyl_substituent(
    mol: &AnalytMol,
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    depth: usize,
) -> Option<String> {
    if depth > 3 {
        return None;
    }
    let is_in_ring = |a: usize| rings.iter().any(|r| r.contains(&a));
    // Find longest acyclic carbon chain starting at `start` (avoiding `parent` and rings).
    fn dfs_chain(
        mol: &AnalytMol,
        cur: usize,
        prev: usize,
        adj: &[Vec<(usize, usize)>],
        is_in_ring: &dyn Fn(usize) -> bool,
        path: &mut Vec<usize>,
        best: &mut Vec<usize>,
    ) {
        if path.len() > best.len() {
            *best = path.clone();
        }
        if path.len() >= 12 {
            return;
        }
        for &(nb, _) in &adj[cur] {
            if nb == prev || mol.atoms[nb].element != "C" || is_in_ring(nb) || path.contains(&nb) {
                continue;
            }
            path.push(nb);
            dfs_chain(mol, nb, cur, adj, is_in_ring, path, best);
            path.pop();
        }
    }
    let mut path = vec![start];
    let mut best = vec![start];
    dfs_chain(mol, start, parent, adj, &is_in_ring, &mut path, &mut best);
    let cset: HashSet<usize> = best.iter().copied().collect();
    let len = best.len();

    // Verify no double/triple bonds inside the alkyl substituent chain; when any
    // carbon-carbon multiple bond exists inside the substituent subtree, select
    // the principal chain through `start` (e.g., `prop-1-en-2-yl`, `buta-1,3-dien-2-yl`).
    let has_unsat_subtree = {
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        let mut found = false;
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            for &(nb, bi) in &adj[u] {
                if nb == parent || is_in_ring(nb) || mol.atoms[nb].element != "C" {
                    continue;
                }
                if mol.bonds[bi].order > 1 {
                    found = true;
                    break;
                }
                if !seen.contains(&nb) {
                    stack.push(nb);
                }
            }
            if found {
                break;
            }
        }
        found
    };
    if has_unsat_subtree {
        // Collect all simple acyclic carbon paths containing `start` (avoiding `parent` and rings).
        let mut sub_atoms = Vec::new();
        let mut seen = HashSet::new();
        let mut st = vec![start];
        while let Some(u) = st.pop() {
            if !seen.insert(u) {
                continue;
            }
            sub_atoms.push(u);
            for &(nb, _) in &adj[u] {
                if nb != parent
                    && !is_in_ring(nb)
                    && mol.atoms[nb].element == "C"
                    && !seen.contains(&nb)
                {
                    st.push(nb);
                }
            }
        }
        let path_score = |p: &[usize]| -> (usize, usize, usize) {
            let mut mult = 0usize;
            let mut dbl = 0usize;
            for w in p.windows(2) {
                if let Some(bi) = mol.bond_between(w[0], w[1]) {
                    let ord = mol.bonds[bi].order;
                    if ord > 1 {
                        mult += 1;
                    }
                    if ord == 2 {
                        dbl += 1;
                    }
                }
            }
            (mult, p.len(), dbl)
        };
        let mut best_u_score = (0usize, 0usize, 0usize);
        let mut best_u_path: Vec<usize> = Vec::new();
        let mut stack: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &s in &sub_atoms {
            stack.push((s, usize::MAX, vec![s]));
        }
        let mut steps = 0usize;
        while let Some((cur, prev, path)) = stack.pop() {
            steps += 1;
            if steps > 2048 || path.len() > 16 {
                continue;
            }
            let mut extended = false;
            for &(nb, _) in &adj[cur] {
                if nb != prev
                    && nb != parent
                    && !is_in_ring(nb)
                    && mol.atoms[nb].element == "C"
                    && !path.contains(&nb)
                {
                    extended = true;
                    let mut np = path.clone();
                    np.push(nb);
                    stack.push((nb, cur, np));
                }
            }
            if !extended && path.contains(&start) {
                let sc = path_score(&path);
                if sc > best_u_score {
                    best_u_score = sc;
                    best_u_path = path;
                }
            }
        }
        if best_u_path.len() >= 2 && best_u_score.0 > 0 {
            let ulen = best_u_path.len();
            let uset: HashSet<usize> = best_u_path.iter().copied().collect();
            let mut u_dbl = Vec::new();
            let mut u_tri = Vec::new();
            for i in 0..ulen - 1 {
                if let Some(bi) = mol.bond_between(best_u_path[i], best_u_path[i + 1]) {
                    match mol.bonds[bi].order {
                        2 => u_dbl.push(i),
                        3 => u_tri.push(i),
                        _ => {}
                    }
                }
            }
            let mut u_subs: Vec<(usize, String)> = Vec::new();
            let mut ok = true;
            for (pos, &c) in best_u_path.iter().enumerate() {
                for &(nb, bi) in &adj[c] {
                    if nb == parent || uset.contains(&nb) || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    if mol.bonds[bi].order != 1 {
                        if mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2 {
                            u_subs.push((pos, "oxo".to_string()));
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, c, adj, stereo, depth) {
                        u_subs.push((pos, sn));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                let att_pos = best_u_path.iter().position(|&x| x == start)?;
                let score_dir = |rev: bool| -> (usize, Vec<usize>, Vec<usize>, Vec<usize>) {
                    let att = if rev { ulen - att_pos } else { att_pos + 1 };
                    let mut all_u: Vec<usize> = u_dbl
                        .iter()
                        .chain(u_tri.iter())
                        .map(|&p| if rev { ulen - 1 - p } else { p + 1 })
                        .collect();
                    all_u.sort_unstable();
                    let mut dl: Vec<usize> = u_dbl
                        .iter()
                        .map(|&p| if rev { ulen - 1 - p } else { p + 1 })
                        .collect();
                    dl.sort_unstable();
                    let mut sl: Vec<usize> = u_subs
                        .iter()
                        .map(|(p, _)| if rev { ulen - *p } else { *p + 1 })
                        .collect();
                    sl.sort_unstable();
                    (att, all_u, dl, sl)
                };
                let rev = score_dir(true) < score_dir(false);
                let map_loc = |p: usize| if rev { ulen - p } else { p + 1 };
                let map_bond = |p: usize| if rev { ulen - 1 - p } else { p + 1 };
                let att_loc = map_loc(att_pos);
                let mut msubs: Vec<(usize, String)> =
                    u_subs.into_iter().map(|(p, s)| (map_loc(p), s)).collect();
                msubs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let mut d_locs: Vec<usize> = u_dbl.iter().map(|&p| map_bond(p)).collect();
                d_locs.sort_unstable();
                let mut t_locs: Vec<usize> = u_tri.iter().map(|&p| map_bond(p)).collect();
                t_locs.sort_unstable();
                let unsat = if !d_locs.is_empty() && !t_locs.is_empty() {
                    let ds = d_locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let ts = t_locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let euph = if d_locs.len() >= 2 { "a" } else { "" };
                    format!(
                        "{euph}-{ds}-{}en-{ts}-{}yn",
                        mult_prefix(d_locs.len()),
                        mult_prefix(t_locs.len())
                    )
                } else if !d_locs.is_empty() {
                    let ds = d_locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let euph = if d_locs.len() >= 2 { "a" } else { "" };
                    format!("{euph}-{ds}-{}en", mult_prefix(d_locs.len()))
                } else {
                    let ts = t_locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let euph = if t_locs.len() >= 2 { "a" } else { "" };
                    format!("{euph}-{ts}-{}yn", mult_prefix(t_locs.len()))
                };
                let mut st_descs: Vec<(usize, char)> = Vec::new();
                for (pos, &c) in best_u_path.iter().enumerate() {
                    if let Some(&rs) = stereo.atom_rs.get(&c) {
                        st_descs.push((map_loc(pos), rs));
                    }
                }
                for &p in &u_dbl {
                    if let Some(bi) = mol.bond_between(best_u_path[p], best_u_path[p + 1]) {
                        if let Some(&ez) = stereo.bond_ez.get(&bi) {
                            st_descs.push((map_bond(p), ez));
                        }
                    }
                }
                st_descs.sort_by_key(|&(l, _)| l);
                let st_prefix = if st_descs.is_empty() {
                    String::new()
                } else {
                    let inner = st_descs
                        .iter()
                        .map(|(l, ch)| format!("{l}{ch}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("({inner})-")
                };
                return Some(format!(
                    "{st_prefix}{}{}{unsat}-{att_loc}-yl",
                    format_substituent_prefix(&msubs),
                    alkane_stem(ulen)
                ));
            }
        }
        return None;
    }
    for i in 0..len.saturating_sub(1) {
        let bi = mol.bond_between(best[i], best[i + 1])?;
        if mol.bonds[bi].order != 1 {
            return None;
        }
    }

    let mut subs: Vec<(usize, String)> = Vec::new();
    for (pos, &c) in best.iter().enumerate() {
        for &(nb, bi) in &adj[c] {
            if nb == parent || cset.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            if mol.bonds[bi].order != 1 {
                if mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2 {
                    subs.push((pos + 1, "oxo".to_string()));
                    continue;
                }
                return None;
            }
            let sn = describe_substituent_ex(mol, nb, c, adj, stereo, depth)?;
            subs.push((pos + 1, sn));
        }
    }
    if subs.is_empty() {
        return Some(format!("{}yl", alkane_stem(len)));
    }
    subs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    // Preserve CIP (R)/(S) stereodescriptors inside the substituent chain.
    let mut st_descs: Vec<(usize, char)> = Vec::new();
    for (pos, &c) in best.iter().enumerate() {
        if let Some(&rs) = stereo.atom_rs.get(&c) {
            st_descs.push((pos + 1, rs));
        }
    }
    let st_prefix = if st_descs.is_empty() {
        String::new()
    } else {
        let inner = st_descs
            .iter()
            .map(|(l, ch)| format!("{l}{ch}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("({inner})-")
    };
    let prefix = if len == 1 && subs.len() == 1 && subs[0].0 == 1 {
        wrap_compound_sub(&subs[0].1)
    } else {
        format_substituent_prefix(&subs)
    };
    Some(format!("{st_prefix}{prefix}{}yl", alkane_stem(len)))
}

fn attach_recursive_substituent(
    mol: &mut AnalytMol,
    target: usize,
    sub: &str,
    sub_stereo: &[(Option<usize>, char)],
    depth: usize,
) -> Result<bool, String> {
    if depth > 4 {
        return Ok(false);
    }

    // 1. Substituted phenyl: "<prefix>phenyl"
    if let Some(prefix) = sub.strip_suffix("phenyl") {
        let prefix = prefix.trim_end_matches('-');
        let c0 = mol.add_atom(AnalytAtom::new("C"));
        mol.add_bond(AnalytBond::single(target, c0));
        let mut ring_atoms = vec![c0];
        let mut prev = c0;
        for i in 1..6 {
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::aromatic_bond(
                prev,
                c,
                if i % 2 == 1 { 2 } else { 1 },
            ));
            ring_atoms.push(c);
            prev = c;
        }
        mol.add_bond(AnalytBond::aromatic_bond(prev, c0, 1));
        if !prefix.is_empty() {
            for (loc, s) in parse_substituent_list(prefix)? {
                if loc == 0 || loc > 6 {
                    return Err(format!("invalid phenyl locant {loc} in '{sub}'"));
                }
                attach_substituent_rec(mol, ring_atoms[loc - 1], &s, depth + 1)?;
            }
        }
        return Ok(true);
    }

    // 2a. Carbamate substituent: "<osub>carbonylamino" (e.g., (benzyloxycarbonyl)amino).
    if let Some(carb_base) = sub.strip_suffix("amino") {
        let carb_inner = unwrap_one_enclosing(carb_base).unwrap_or(carb_base);
        if let Some(o_raw) = carb_inner.strip_suffix("carbonyl") {
            let o_inner = unwrap_one_enclosing(o_raw).unwrap_or(o_raw);
            let o_norm = if o_inner == "phenylmethyloxy" {
                "benzyloxy"
            } else {
                o_inner
            };
            if o_norm.ends_with("oxy") && !o_norm.is_empty() {
                let n = mol.add_atom(AnalytAtom::new("N"));
                let c = mol.add_atom(AnalytAtom::new("C"));
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(target, n));
                mol.add_bond(AnalytBond::single(n, c));
                mol.add_bond(AnalytBond::double(c, o));
                attach_substituent_rec(mol, c, o_norm, depth + 1)?;
                return Ok(true);
            }
        }
    }

    // 2. Substituted phenoxy / alkoxy / amino / sulfanyl with wrapped prefix.
    for (suf, elem) in [
        ("phenoxy", "O"),
        ("oxy", "O"),
        ("amino", "N"),
        ("sulfanyl", "S"),
    ] {
        if let Some(base) = sub.strip_suffix(suf) {
            if base.is_empty() {
                continue;
            }
            let inner = if suf == "phenoxy" {
                format!("{base}phenyl")
            } else {
                unwrap_one_enclosing(base).unwrap_or(base).to_string()
            };
            if inner == sub || inner.is_empty() {
                continue;
            }
            let het = mol.add_atom(AnalytAtom::new(elem));
            mol.add_bond(AnalytBond::single(target, het));
            let ok = attach_substituent_rec(mol, het, &inner, depth + 1);
            if ok.is_ok() {
                return Ok(true);
            }
            // Rollback if recursive parse failed? Easier: avoid mutating before verifying.
            let _ = ok;
            return Ok(false);
        }
    }

    // 3. Heteroaryl & saturated heterocycle radicals: "<stem>-<loc>-yl".
    for (stem, smi) in [
        ("pyridin", "c1ccncc1"),
        ("furan", "c1ccoc1"),
        ("thiophen", "c1ccsc1"),
        ("1h-pyrrol", "c1cc[nH]c1"),
        ("1h-imidazol", "c1c[nH]cn1"),
        ("1h-pyrazol", "c1cn[nH]c1"),
        ("oxiran", "C1CO1"),
        ("oxetan", "C1COC1"),
        ("oxolan", "C1CCOC1"),
        ("oxan", "C1CCOCC1"),
        ("pyrrolidin", "C1CCNC1"),
        ("piperidin", "C1CCNCC1"),
        ("morpholin", "C1COCCN1"),
    ] {
        if let Some(rest) = sub.strip_prefix(stem) {
            if let Some(loc_str) = rest.strip_prefix('-').and_then(|r| r.strip_suffix("-yl")) {
                if let Ok(loc) = loc_str.parse::<usize>() {
                    let frag = AnalytMol::from_smiles(smi)?;
                    let rings = frag.sssr_rings();
                    let ring = &rings[0];
                    let ordered: Vec<usize> = if matches!(stem, "1h-pyrazol" | "1h-imidazol") {
                        let n_positions: Vec<usize> = ring
                            .iter()
                            .enumerate()
                            .filter(|&(_, &a)| frag.atoms[a].element == "N")
                            .map(|(i, _)| i)
                            .collect();
                        let nh_pos = n_positions
                            .iter()
                            .copied()
                            .find(|&p| frag.total_h_count(ring[p]) == 1)
                            .unwrap_or(0);
                        let other_n = n_positions
                            .iter()
                            .copied()
                            .find(|&p| p != nh_pos)
                            .unwrap_or(nh_pos);
                        let len = ring.len() as isize;
                        let dir = [1isize, -1isize]
                            .into_iter()
                            .min_by_key(|&d| {
                                ((other_n as isize - nh_pos as isize) * d).rem_euclid(len)
                            })
                            .unwrap_or(1);
                        (0..ring.len())
                            .map(|k| {
                                let idx = (nh_pos as isize + k as isize * dir).rem_euclid(len);
                                ring[idx as usize]
                            })
                            .collect()
                    } else {
                        let het_pos = ring
                            .iter()
                            .position(|&a| {
                                matches!(frag.atoms[a].element.as_str(), "O" | "S" | "N")
                            })
                            .unwrap_or(0);
                        (0..ring.len())
                            .map(|k| ring[(het_pos + k) % ring.len()])
                            .collect()
                    };
                    if loc == 0 || loc > ordered.len() {
                        return Err(format!("invalid locant {loc} for '{sub}'"));
                    }
                    let offset = mol.atoms.len();
                    for a in &frag.atoms {
                        mol.add_atom(a.clone());
                    }
                    for b in &frag.bonds {
                        let mut nb = b.clone();
                        nb.a += offset;
                        nb.b += offset;
                        mol.add_bond(nb);
                    }
                    let att = offset + ordered[loc - 1];
                    dec_implicit_h(mol, att, 1);
                    mol.add_bond(AnalytBond::single(target, att));
                    return Ok(true);
                }
            }
        }
    }

    // 3b. Fused heteroaromatic/carbocyclic radicals: "<fused>-<loc>-yl" (e.g., 1H-indol-3-yl, quinolin-3-yl).
    for &(tname, smi) in fused_templates() {
        let stem = tname
            .to_ascii_lowercase()
            .strip_suffix('e')
            .unwrap_or(&tname.to_ascii_lowercase())
            .to_string();
        if let Some(rest) = sub.strip_prefix(&stem) {
            if let Some(loc_str) = rest.strip_prefix('-').and_then(|r| r.strip_suffix("-yl")) {
                if let Ok(loc) = loc_str.parse::<usize>() {
                    let mut frag = AnalytMol::from_smiles(smi)?;
                    frag.perceive_aromaticity();
                    if let Some(ord) = canonical_template_order(tname, &frag) {
                        if loc >= 1 && loc <= ord.len() {
                            let offset = mol.atoms.len();
                            for a in &frag.atoms {
                                mol.add_atom(a.clone());
                            }
                            for b in &frag.bonds {
                                let mut nb = b.clone();
                                nb.a += offset;
                                nb.b += offset;
                                mol.add_bond(nb);
                            }
                            let att = offset + ord[loc - 1];
                            dec_implicit_h(mol, att, 1);
                            mol.add_bond(AnalytBond::single(target, att));
                            return Ok(true);
                        }
                    }
                }
            }
        }
    }

    // 3c. Substituted saturated cycloalkyl radicals: "<prefix>cyclo<stem>yl"
    //     (e.g., "1-hydroxycyclohexyl", "4-methylcyclopentyl").
    if let Some(without_yl) = sub.strip_suffix("yl") {
        let mut stems: Vec<(usize, String)> = (3..=8).map(|n| (n, alkane_stem(n))).collect();
        stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
        for (n, stem) in stems {
            let cstem = format!("cyclo{stem}");
            if let Some(prefix) = without_yl.strip_suffix(&cstem) {
                let prefix = prefix.trim_end_matches('-');
                let subs = if prefix.is_empty() {
                    Vec::new()
                } else {
                    match parse_substituent_list(prefix) {
                        Ok(v) => v,
                        Err(_) => continue,
                    }
                };
                let c0 = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(target, c0));
                let mut ring_atoms = vec![c0];
                let mut prev = c0;
                for _ in 1..n {
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(prev, c));
                    ring_atoms.push(c);
                    prev = c;
                }
                mol.add_bond(AnalytBond::single(prev, c0));
                for (loc, s) in subs {
                    if loc == 0 || loc > n {
                        return Err(format!("invalid cycloalkyl locant {loc} in '{sub}'"));
                    }
                    attach_substituent_rec(mol, ring_atoms[loc - 1], &s, depth + 1)?;
                }
                return Ok(true);
            }
        }
    }

    // 4a. General internal-attachment / unsaturated acyclic radicals:
    //     "<prefix><stem><unsat>-<att>-yl" (e.g., "prop-1-en-2-yl", "propan-2-yl",
    //     "buta-1,3-dien-2-yl", "but-1-en-3-yn-2-yl", "2-methylprop-2-en-1-yl").
    if let Some(before_yl) = sub.strip_suffix("-yl") {
        if let Some((before_att, att_str)) = before_yl.rsplit_once('-') {
            if !att_str.is_empty() && att_str.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(att_loc) = att_str.parse::<usize>() {
                    if att_loc >= 1 {
                        let mut depth_mask = vec![0usize; before_att.len()];
                        let mut cur_d = 0usize;
                        for (bi, ch) in before_att.char_indices() {
                            if ch == '(' || ch == '[' {
                                cur_d += 1;
                                depth_mask[bi] = cur_d;
                            } else if ch == ')' || ch == ']' {
                                depth_mask[bi] = cur_d;
                                cur_d = cur_d.saturating_sub(1);
                            } else {
                                depth_mask[bi] = cur_d;
                            }
                        }
                        let mut stems: Vec<(usize, String)> =
                            (1..=20).map(|n| (n, alkane_stem(n))).collect();
                        stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
                        let mut matched_root: Option<(usize, usize, usize)> = None;
                        for (n, stem) in stems {
                            let mut search_end = before_att.len();
                            while let Some(pos) = before_att[..search_end].rfind(&stem) {
                                search_end = pos;
                                if depth_mask.get(pos).copied().unwrap_or(0) != 0 {
                                    continue;
                                }
                                let after = &before_att[pos + stem.len()..];
                                if after == "an"
                                    || after.starts_with("en")
                                    || after.starts_with("yn")
                                    || after.starts_with("a-")
                                    || after.starts_with('-')
                                {
                                    matched_root = Some((pos, pos + stem.len(), n));
                                    break;
                                }
                            }
                            if matched_root.is_some() {
                                break;
                            }
                        }
                        if let Some((r_start, r_end, chain_len)) = matched_root {
                            if att_loc <= chain_len {
                                let prefix = before_att[..r_start].trim_end_matches('-');
                                let tail = &before_att[r_end..];
                                let synth = format!("meth{tail}");
                                if let Ok((_, unsats, suf_opt)) =
                                    split_root_unsats_and_suffix(&synth)
                                {
                                    if suf_opt.is_none() {
                                        let subs = if prefix.is_empty() {
                                            Ok(Vec::new())
                                        } else {
                                            parse_substituent_list(prefix)
                                        };
                                        if let Ok(subs) = subs {
                                            let mut chain = Vec::with_capacity(chain_len);
                                            for _ in 0..chain_len {
                                                chain.push(mol.add_atom(AnalytAtom::new("C")));
                                            }
                                            for i in 0..chain_len - 1 {
                                                mol.add_bond(AnalytBond::single(
                                                    chain[i],
                                                    chain[i + 1],
                                                ));
                                            }
                                            for (ord, locs) in unsats {
                                                let tlocs =
                                                    if locs.is_empty() { vec![1] } else { locs };
                                                for loc in tlocs {
                                                    if loc >= 1 && loc < chain_len {
                                                        if let Some(bi) = mol.bond_between(
                                                            chain[loc - 1],
                                                            chain[loc],
                                                        ) {
                                                            mol.bonds[bi].order = ord;
                                                        }
                                                    }
                                                }
                                            }
                                            mol.add_bond(AnalytBond::single(
                                                target,
                                                chain[att_loc - 1],
                                            ));
                                            for (loc, s) in subs {
                                                if loc == 0 || loc > chain_len {
                                                    return Err(format!(
                                                        "invalid radical locant {loc} in '{sub}'"
                                                    ));
                                                }
                                                attach_substituent_rec(
                                                    mol,
                                                    chain[loc - 1],
                                                    &s,
                                                    depth + 1,
                                                )?;
                                            }
                                            for (loc_opt, ch) in sub_stereo {
                                                let loc = loc_opt.unwrap_or(1);
                                                match ch {
                                                    'R' | 'r' if loc >= 1 && loc <= chain_len => {
                                                        mol.atoms[chain[loc - 1]].stereo_tag =
                                                            crate::chem_analyt::AtomStereoTag::R;
                                                    }
                                                    'S' | 's' if loc >= 1 && loc <= chain_len => {
                                                        mol.atoms[chain[loc - 1]].stereo_tag =
                                                            crate::chem_analyt::AtomStereoTag::S;
                                                    }
                                                    'E' | 'e' if loc >= 1 && loc < chain_len => {
                                                        if let Some(bi) = mol.bond_between(
                                                            chain[loc - 1],
                                                            chain[loc],
                                                        ) {
                                                            mol.bonds[bi].stereo =
                                                                crate::chem_analyt::BondStereoTag::Trans;
                                                        }
                                                    }
                                                    'Z' | 'z' if loc >= 1 && loc < chain_len => {
                                                        if let Some(bi) = mol.bond_between(
                                                            chain[loc - 1],
                                                            chain[loc],
                                                        ) {
                                                            mol.bonds[bi].stereo =
                                                                crate::chem_analyt::BondStereoTag::Cis;
                                                        }
                                                    }
                                                    _ => {}
                                                }
                                            }
                                            return Ok(true);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. General substituted/branched alkyl substituent: "<prefix><stem>yl".
    if let Some(without_yl) = sub.strip_suffix("yl") {
        // Sort alkane stems by byte length descending so "meth" beats "eth" in "methyl".
        let mut stems: Vec<(usize, String)> = (1..=16).map(|n| (n, alkane_stem(n))).collect();
        stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
        for (n, stem) in stems {
            if let Some(prefix) = without_yl.strip_suffix(&stem) {
                let prefix = prefix.trim_end_matches('-');
                if prefix.is_empty() {
                    continue;
                }
                if let Ok(subs) = parse_substituent_list(prefix) {
                    let mut chain = Vec::with_capacity(n);
                    let mut prev = target;
                    for _ in 0..n {
                        let c = mol.add_atom(AnalytAtom::new("C"));
                        mol.add_bond(AnalytBond::single(prev, c));
                        chain.push(c);
                        prev = c;
                    }
                    for (loc, s) in subs {
                        if loc == 0 || loc > n {
                            return Err(format!(
                                "invalid alkyl substituent locant {loc} in '{sub}'"
                            ));
                        }
                        attach_substituent_rec(mol, chain[loc - 1], &s, depth + 1)?;
                    }
                    for (loc_opt, ch) in sub_stereo {
                        let loc = loc_opt.unwrap_or(1);
                        if loc >= 1 && loc <= n {
                            match ch {
                                'R' | 'r' => {
                                    mol.atoms[chain[loc - 1]].stereo_tag =
                                        crate::chem_analyt::AtomStereoTag::R;
                                }
                                'S' | 's' => {
                                    mol.atoms[chain[loc - 1]].stereo_tag =
                                        crate::chem_analyt::AtomStereoTag::S;
                                }
                                _ => {}
                            }
                        }
                    }
                    return Ok(true);
                }
            }
        }
    }

    Ok(false)
}

fn name_substituted_sat_heterocycle(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    pname: &str,
) -> Option<String> {
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let n = ring.len();
    // Anchor priority: O > S > N (Hantzsch-Widman).
    let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
        "O" => 0usize,
        "S" => 1,
        "N" => 2,
        _ => 9,
    };
    let anchor_pos = (0..n).min_by_key(|&i| het_prio(ring[i]))?;

    let mut subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
            subs.push((pos, sn));
        }
    }
    if subs.is_empty() {
        return Some(pname.to_string());
    }

    // Choose direction minimizing heteroatom locants FIRST, then substituent locants.
    type HetDirBest = (isize, Vec<usize>, Vec<(usize, String)>);
    let mut best: Option<HetDirBest> = None;
    for dir in [1isize, -1isize] {
        let mut hlocs: Vec<usize> = (0..n)
            .filter(|&k| het_prio(ring[k]) < 9)
            .map(|k| ((k as isize - anchor_pos as isize) * dir).rem_euclid(n as isize) as usize + 1)
            .collect();
        hlocs.sort_unstable();
        let mut mapped: Vec<(usize, String)> = subs
            .iter()
            .map(|(p, s)| {
                let raw = (*p as isize - anchor_pos as isize) * dir;
                let loc = raw.rem_euclid(n as isize) as usize + 1;
                (loc, s.clone())
            })
            .collect();
        mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let replace = match &best {
            None => true,
            Some((_, bh, b)) => {
                hlocs < *bh
                    || (hlocs == *bh && {
                        let cmp = mapped.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0));
                        cmp == std::cmp::Ordering::Less
                            || (cmp == std::cmp::Ordering::Equal
                                && mapped.iter().map(|x| &x.1).cmp(b.iter().map(|x| &x.1))
                                    == std::cmp::Ordering::Less)
                    })
            }
        };
        if replace {
            best = Some((dir, hlocs, mapped));
        }
    }
    let (dir, _, mapped) = best?;
    let mut st_descs: Vec<(usize, char)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        if let Some(&rs) = stereo.atom_rs.get(&ra) {
            let raw = (pos as isize - anchor_pos as isize) * dir;
            let loc = raw.rem_euclid(n as isize) as usize + 1;
            st_descs.push((loc, rs));
        }
    }
    st_descs.sort_by_key(|&(l, _)| l);
    let st_prefix = if st_descs.is_empty() {
        String::new()
    } else {
        let inner = st_descs
            .iter()
            .map(|(l, c)| format!("{l}{c}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("({inner})-")
    };
    let pref = format_substituent_prefix(&mapped);
    let sep = if !pref.is_empty() && pname.as_bytes()[0].is_ascii_digit() {
        "-"
    } else {
        ""
    };
    Some(format!("{st_prefix}{pref}{sep}{pname}"))
}

fn try_parse_saturated_heterocycle(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    for (parent, smi) in [
        ("1,3-dioxolane", "C1COCO1"),
        ("1,4-dioxane", "C1COCCO1"),
        ("oxirane", "C1CO1"),
        ("thiirane", "C1CS1"),
        ("aziridine", "C1CN1"),
        ("oxetane", "C1COC1"),
        ("azetidine", "C1CNC1"),
        ("oxolane", "C1CCOC1"),
        ("thiolane", "C1CCSC1"),
        ("pyrrolidine", "C1CCNC1"),
        ("1,3-dioxane", "C1COCOC1"),
        ("oxane", "C1CCOCC1"),
        ("thiane", "C1CCSCC1"),
        ("piperidine", "C1CCNCC1"),
        ("piperazine", "C1CNCCN1"),
        ("morpholine", "C1COCCN1"),
    ] {
        let Some(prefix) = core.strip_suffix(parent) else {
            continue;
        };
        let mut mol = AnalytMol::from_smiles(smi)?;
        let rings = mol.sssr_rings();
        let ring = rings[0].clone();
        let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
            "O" => 0usize,
            "S" => 1,
            "N" => 2,
            _ => 9,
        };
        let n_r = ring.len();
        let anchor_pos = (0..n_r).min_by_key(|&i| het_prio(ring[i])).unwrap_or(0);
        let fwd_hets: Vec<usize> = (0..n_r)
            .filter(|&k| het_prio(ring[(anchor_pos + k) % n_r]) < 9)
            .collect();
        let rev_hets: Vec<usize> = (0..n_r)
            .filter(|&k| het_prio(ring[(anchor_pos + n_r - k) % n_r]) < 9)
            .collect();
        let dir: isize = if rev_hets < fwd_hets { -1 } else { 1 };
        let ordered: Vec<usize> = (0..n_r)
            .map(|k| {
                ring[(anchor_pos as isize + k as isize * dir).rem_euclid(n_r as isize) as usize]
            })
            .collect();
        let prefix = prefix.trim_end_matches('-');
        if !prefix.is_empty() {
            for (loc, sub) in parse_substituent_list(prefix)? {
                if loc == 0 || loc > ordered.len() {
                    return Err(format!("invalid locant {loc} for '{parent}'"));
                }
                attach_substituent(&mut mol, ordered[loc - 1], &sub)?;
            }
        }
        for (loc_opt, ch) in stereo_descs {
            let loc = loc_opt.unwrap_or(2);
            if loc >= 1 && loc <= ordered.len() {
                match ch {
                    'R' | 'r' => {
                        mol.atoms[ordered[loc - 1]].stereo_tag =
                            crate::chem_analyt::AtomStereoTag::R;
                    }
                    'S' | 's' => {
                        mol.atoms[ordered[loc - 1]].stereo_tag =
                            crate::chem_analyt::AtomStereoTag::S;
                    }
                    _ => {}
                }
            }
        }
        return Ok(Some(mol));
    }
    Ok(None)
}

fn try_name_general_ester(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    if has_carboxylic_or_sulfonic_acid(mol, adj) {
        return None;
    }
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    // Find all non-ring ester carbonyls: C(=O)-O-R (where O-R is single bond and O has degree 2).
    let mut esters: Vec<(usize, usize, usize)> = Vec::new(); // (c_co, o_est, c_r)
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "C" || rset.contains(&i) {
            continue;
        }
        let has_dbl_o = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        if !has_dbl_o {
            continue;
        }
        for &(oe, bi) in &adj[i] {
            if mol.atoms[oe].element == "O"
                && mol.bonds[bi].order == 1
                && !rset.contains(&oe)
                && adj[oe].len() == 2
            {
                if let Some(cr) = adj[oe]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != i && mol.atoms[x].element == "C")
                {
                    esters.push((i, oe, cr));
                }
            }
        }
    }
    if esters.is_empty() {
        return None;
    }

    // Case 1: Diester on an acyclic chain (e.g., diethyl 2-acetylbutanedioate).
    if esters.len() == 2 {
        let (c1, o1, r1) = esters[0];
        let (c2, o2, r2) = esters[1];
        let rn1 = describe_substituent_ex(mol, r1, o1, adj, stereo, 0)?;
        let rn2 = describe_substituent_ex(mol, r2, o2, adj, stereo, 0)?;
        if rn1 == rn2 {
            // Find unique carbon path between c1 and c2.
            let mut parent_map = vec![usize::MAX; mol.atoms.len()];
            let mut q = VecDeque::new();
            parent_map[c1] = c1;
            q.push_back(c1);
            while let Some(u) = q.pop_front() {
                if u == c2 {
                    break;
                }
                for &(v, _) in &adj[u] {
                    if mol.atoms[v].element == "C"
                        && !rset.contains(&v)
                        && parent_map[v] == usize::MAX
                    {
                        parent_map[v] = u;
                        q.push_back(v);
                    }
                }
            }
            if parent_map[c2] != usize::MAX {
                let mut chain = Vec::new();
                let mut cur = c2;
                while cur != c1 {
                    chain.push(cur);
                    cur = parent_map[cur];
                }
                chain.push(c1);
                chain.reverse();
                let len = chain.len();
                let cset: HashSet<usize> = chain.iter().copied().collect();
                let mut subs: Vec<(usize, String)> = Vec::new();
                let mut ok = true;
                for (pos, &c) in chain.iter().enumerate() {
                    if pos == 0 || pos == len - 1 {
                        continue;
                    }
                    for &(nb, _) in &adj[c] {
                        if cset.contains(&nb) || mol.atoms[nb].element == "H" {
                            continue;
                        }
                        if let Some(sn) = describe_substituent_ex(mol, nb, c, adj, stereo, 0) {
                            subs.push((pos, sn));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    let mut double_pos = Vec::new();
                    let mut triple_pos = Vec::new();
                    for i in 0..len.saturating_sub(1) {
                        if let Some(bi) = mol.bond_between(chain[i], chain[i + 1]) {
                            match mol.bonds[bi].order {
                                2 => double_pos.push(i),
                                3 => triple_pos.push(i),
                                _ => {}
                            }
                        }
                    }
                    let mut fwd_locs: Vec<usize> = subs.iter().map(|(p, _)| p + 1).collect();
                    let mut rev_locs: Vec<usize> = subs.iter().map(|(p, _)| len - p).collect();
                    fwd_locs.sort_unstable();
                    rev_locs.sort_unstable();
                    let rev = rev_locs < fwd_locs;
                    let map_loc = |p: usize| if rev { len - p } else { p + 1 };
                    let map_bond_loc = |p: usize| if rev { len - 1 - p } else { p + 1 };
                    let mut msubs: Vec<(usize, String)> =
                        subs.into_iter().map(|(p, s)| (map_loc(p), s)).collect();
                    msubs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let mut st_descs: Vec<(usize, char)> = Vec::new();
                    for (pos, &c) in chain.iter().enumerate() {
                        if let Some(&rs) = stereo.atom_rs.get(&c) {
                            st_descs.push((map_loc(pos), rs));
                        }
                    }
                    for &p in &double_pos {
                        if let Some(bi) = mol.bond_between(chain[p], chain[p + 1]) {
                            if let Some(&ez) = stereo.bond_ez.get(&bi) {
                                st_descs.push((map_bond_loc(p), ez));
                            }
                        }
                    }
                    st_descs.sort_by_key(|&(l, _)| l);
                    let st_p = if st_descs.is_empty() {
                        String::new()
                    } else {
                        let inner = st_descs
                            .iter()
                            .map(|(l, ch)| format!("{l}{ch}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("({inner})-")
                    };
                    let unsat = if !double_pos.is_empty() {
                        let mut locs: Vec<usize> =
                            double_pos.iter().map(|&p| map_bond_loc(p)).collect();
                        locs.sort_unstable();
                        let lstr = locs
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("-{lstr}-{}en", mult_prefix(locs.len()))
                    } else if !triple_pos.is_empty() {
                        let mut locs: Vec<usize> =
                            triple_pos.iter().map(|&p| map_bond_loc(p)).collect();
                        locs.sort_unstable();
                        let lstr = locs
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("-{lstr}-{}yn", mult_prefix(locs.len()))
                    } else {
                        "an".to_string()
                    };
                    let r_pref = if is_compound_sub(&rn1) {
                        format!("bis{}", wrap_enclosing(&rn1))
                    } else {
                        format!("di{rn1}")
                    };
                    return Some(format!(
                        "{r_pref} {st_p}{}{}{unsat}edioate",
                        format_substituent_prefix(&msubs),
                        alkane_stem(len)
                    ));
                }
            }
        }
    }

    // Case 2: Single ester.
    if esters.len() != 1 {
        return None;
    }
    let (c_co, o_est, c_r) = esters[0];
    let r_name = describe_substituent_ex(mol, c_r, o_est, adj, stereo, 0)?;
    // IUPAC 2013 P-65.6.3.2.1: standalone ester alkyl word carries no outer parens.
    let r_out = if r_name == "phenylmethyl" {
        "benzyl"
    } else {
        r_name.as_str()
    };

    // Check acyl neighbor of c_co.
    let acyl_nb = adj[c_co]
        .iter()
        .map(|&(x, _)| x)
        .find(|&x| x != o_est && mol.atoms[x].element != "O");
    match acyl_nb {
        None => Some(format!("{r_out} methanoate")),
        Some(anb) if rings.iter().any(|r| r.len() == 6 && r.contains(&anb)) => {
            // Substituted or unsubstituted benzoate ester (including benzyl benzoate).
            let ring = rings.iter().find(|r| r.len() == 6 && r.contains(&anb))?;
            if !ring
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && mol.aromatic_atoms()[a])
            {
                return None;
            }
            let r0: HashSet<usize> = ring.iter().copied().collect();
            let anchor_pos = ring.iter().position(|&a| a == anb)?;
            let mut subs = Vec::new();
            for (pos, &ra) in ring.iter().enumerate() {
                for &(nb, _) in &adj[ra] {
                    if r0.contains(&nb) || (ra == anb && nb == c_co) || mol.atoms[nb].element == "H"
                    {
                        continue;
                    }
                    let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
                    subs.push((pos, sn));
                }
            }
            let pref = if subs.is_empty() {
                String::new()
            } else {
                let best = best_ring_numbering_from_anchor(6, anchor_pos, &subs);
                format_substituent_prefix(&best)
            };
            Some(format!("{r_out} {pref}benzoate"))
        }
        Some(anb) if !rset.contains(&anb) && mol.atoms[anb].element == "C" => {
            // Acyclic acyl chain (possibly with ring substituents).
            let (chain, unsat, subs, st_prefix) =
                build_rooted_acyclic_chain(mol, c_co, o_est, adj, stereo, rings)?;
            if chain.is_empty() {
                return None;
            }
            Some(format!(
                "{r_out} {st_prefix}{}{}{}oate",
                format_substituent_prefix(&subs),
                alkane_stem(chain.len()),
                unsat
            ))
        }
        _ => None,
    }
}

fn try_parse_general_ester(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    let Some((r_part, acid_part_raw)) = core.split_once(' ') else {
        return Ok(None);
    };
    let acid_part = acid_part_raw.trim();
    if !(acid_part.ends_with("oate") || acid_part.ends_with("benzoate")) {
        return Ok(None);
    }
    let acid_stereo = parse_leading_stereo(acid_part);
    let acid_core = strip_leading_stereo(acid_part);

    // Diester: "(di<alkyl>|bis(<alkyl>)) <prefix><stem>(an|-<locs>-en|-<locs>-yn)edioate"
    if let Some(stem_raw) = acid_core.strip_suffix("edioate") {
        let r_sub = if let Some(rest) = r_part.strip_prefix("bis") {
            match unwrap_one_enclosing(rest) {
                Some(inner) => inner,
                None => return Ok(None),
            }
        } else if let Some(rest) = r_part.strip_prefix("di") {
            rest
        } else {
            return Ok(None);
        };
        let mut depth_m = vec![0usize; stem_raw.len()];
        let mut dp = 0usize;
        for (bi, ch) in stem_raw.char_indices() {
            if ch == '(' || ch == '[' {
                dp += 1;
                depth_m[bi] = dp;
            } else if ch == ')' || ch == ']' {
                depth_m[bi] = dp;
                dp = dp.saturating_sub(1);
            } else {
                depth_m[bi] = dp;
            }
        }
        let mut matched: Option<(usize, &str, &str)> = None;
        for n in (2..=20).rev() {
            let st = alkane_stem(n);
            let mut end = stem_raw.len();
            while let Some(pos) = stem_raw[..end].rfind(&st) {
                end = pos;
                if depth_m.get(pos).copied().unwrap_or(0) != 0 {
                    continue;
                }
                let after = &stem_raw[pos + st.len()..];
                if after == "an"
                    || after == "en"
                    || after == "yn"
                    || (after.starts_with('-') && (after.ends_with("en") || after.ends_with("yn")))
                {
                    matched = Some((n, stem_raw[..pos].trim_end_matches('-'), after));
                    break;
                }
            }
            if matched.is_some() {
                break;
            }
        }
        let Some((len, pref, tail)) = matched else {
            return Ok(None);
        };
        let mut mol = AnalytMol::new();
        let mut chain = Vec::with_capacity(len);
        for _ in 0..len {
            chain.push(mol.add_atom(AnalytAtom::new("C")));
        }
        for i in 0..(len - 1) {
            mol.add_bond(AnalytBond::single(chain[i], chain[i + 1]));
        }
        if tail != "an" {
            let synth = format!("meth{tail}e");
            if let Ok((_, Some((ord, locs)), _)) = split_root_and_suffix(&synth) {
                for loc in locs {
                    if loc >= 1 && loc < len {
                        if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                            mol.bonds[bi].order = ord;
                        }
                    }
                }
            }
        }
        for &end in &[chain[0], chain[len - 1]] {
            let o_dbl = mol.add_atom(AnalytAtom::new("O"));
            let o_est = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::double(end, o_dbl));
            mol.add_bond(AnalytBond::single(end, o_est));
            attach_substituent(&mut mol, o_est, r_sub)?;
        }
        if !pref.is_empty() {
            for (loc, sub) in parse_substituent_list(pref)? {
                if loc == 0 || loc > len {
                    return Err(format!("invalid diester locant {loc} in '{core}'"));
                }
                attach_substituent(&mut mol, chain[loc - 1], &sub)?;
            }
        }
        for (loc_opt, ch) in acid_stereo.iter().chain(stereo_descs.iter()) {
            let loc = loc_opt.unwrap_or(2);
            match ch {
                'R' | 'r' if loc >= 1 && loc <= len => {
                    mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::R;
                }
                'S' | 's' if loc >= 1 && loc <= len => {
                    mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::S;
                }
                'E' | 'e' if loc >= 1 && loc < len => {
                    if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                    }
                }
                'Z' | 'z' if loc >= 1 && loc < len => {
                    if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                    }
                }
                _ => {}
            }
        }
        return Ok(Some(mol));
    }

    // Formate / methanoate ester: "<R> methanoate" or "<R> formate" (supports aryl/benzyl/alkyl R).
    if acid_core == "methanoate" || acid_core == "formate" {
        let mut mol = AnalytMol::from_smiles("O=CO")?;
        let o_idx = find_acid_oh(&mol)?;
        attach_substituent(&mut mol, o_idx, r_part)?;
        return Ok(Some(mol));
    }

    // Substituted benzoate ester: "<alkyl> <prefix>benzoate"
    if let Some(pref_raw) = acid_core.strip_suffix("benzoate") {
        let mut mol = AnalytMol::from_smiles("O=C(O)c1ccccc1")?;
        let ring_carbons: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element == "C" && mol.aromatic_atoms()[i])
            .collect();
        let pref = pref_raw.trim_end_matches('-');
        if !pref.is_empty() {
            for (loc, sub) in parse_substituent_list(pref)? {
                if loc == 0 || loc > 6 {
                    return Err(format!("invalid benzoate locant {loc} in '{core}'"));
                }
                attach_substituent(&mut mol, ring_carbons[loc - 1], &sub)?;
            }
        }
        let o_idx = find_acid_oh(&mol)?;
        attach_substituent(&mut mol, o_idx, r_part)?;
        return Ok(Some(mol));
    }

    // Acyclic ester: "<alkyl> <prefix><stem><unsat>oate"
    if let Some(base) = acid_core.strip_suffix("oate") {
        let mut mol = parse_acyclic_iupac(&format!("{base}e"))
            .or_else(|_| build_carboxylic_acid_from_stem(base))?;
        // Ensure we have a C(=O)O carboxylic acid terminus to attach r_part.
        if find_acid_oh(&mol).is_err() {
            let c0 = 0usize;
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            mol.add_bond(AnalytBond::double(c0, o1));
            mol.add_bond(AnalytBond::single(c0, o2));
        }
        let o_idx = find_acid_oh(&mol)?;
        attach_substituent(&mut mol, o_idx, r_part)?;
        for (loc_opt, ch) in acid_stereo.iter().chain(stereo_descs.iter()) {
            let loc = loc_opt.unwrap_or(1);
            match ch {
                'R' | 'r' if loc >= 1 && loc <= mol.atoms.len() => {
                    mol.atoms[loc - 1].stereo_tag = crate::chem_analyt::AtomStereoTag::R;
                }
                'S' | 's' if loc >= 1 && loc <= mol.atoms.len() => {
                    mol.atoms[loc - 1].stereo_tag = crate::chem_analyt::AtomStereoTag::S;
                }
                'E' | 'e' if loc >= 1 && loc < mol.atoms.len() => {
                    if let Some(bi) = mol.bond_between(loc - 1, loc) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                    }
                }
                'Z' | 'z' if loc >= 1 && loc < mol.atoms.len() => {
                    if let Some(bi) = mol.bond_between(loc - 1, loc) {
                        mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                    }
                }
                _ => {}
            }
        }
        return Ok(Some(mol));
    }

    Ok(None)
}

type RootedChainInfo = (Vec<usize>, String, Vec<(usize, String)>, String);

fn build_rooted_acyclic_chain(
    mol: &AnalytMol,
    root: usize,
    exclude: usize,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<RootedChainInfo> {
    let is_in_ring = |a: usize| rings.iter().any(|r| r.contains(&a));
    let root_is_nitrile = adj[root]
        .iter()
        .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
    fn path_mult_score(mol: &AnalytMol, p: &[usize]) -> usize {
        (0..p.len().saturating_sub(1))
            .filter(|&i| {
                mol.bond_between(p[i], p[i + 1])
                    .is_some_and(|bi| mol.bonds[bi].order > 1)
            })
            .count()
    }
    struct RootDfsCtx<'a> {
        mol: &'a AnalytMol,
        adj: &'a [Vec<(usize, usize)>],
        is_in_ring: &'a dyn Fn(usize) -> bool,
        root_is_nitrile: bool,
    }
    fn dfs_root(
        ctx: &RootDfsCtx<'_>,
        cur: usize,
        prev: usize,
        path: &mut Vec<usize>,
        best: &mut Vec<usize>,
    ) {
        let p_score = (path.len(), path_mult_score(ctx.mol, path));
        let b_score = (best.len(), path_mult_score(ctx.mol, best));
        if p_score > b_score {
            *best = path.clone();
        }
        if path.len() >= 20 {
            return;
        }
        for &(nb, _) in &ctx.adj[cur] {
            if nb == prev
                || ctx.mol.atoms[nb].element != "C"
                || (ctx.is_in_ring)(nb)
                || path.contains(&nb)
            {
                continue;
            }
            // Do not absorb a terminal -C#N into a non-nitrile principal chain (keep as "cyano").
            if !ctx.root_is_nitrile
                && ctx.adj[nb]
                    .iter()
                    .any(|&(x, bi)| ctx.mol.atoms[x].element == "N" && ctx.mol.bonds[bi].order == 3)
            {
                continue;
            }
            path.push(nb);
            dfs_root(ctx, nb, cur, path, best);
            path.pop();
        }
    }
    let mut path = vec![root];
    let mut best = vec![root];
    let dfs_ctx = RootDfsCtx {
        mol,
        adj,
        is_in_ring: &is_in_ring,
        root_is_nitrile,
    };
    dfs_root(&dfs_ctx, root, exclude, &mut path, &mut best);
    let len = best.len();
    let cset: HashSet<usize> = best.iter().copied().collect();

    let mut double_pos = Vec::new();
    let mut triple_pos = Vec::new();
    for i in 0..len.saturating_sub(1) {
        if let Some(bi) = mol.bond_between(best[i], best[i + 1]) {
            match mol.bonds[bi].order {
                2 => double_pos.push(i),
                3 => triple_pos.push(i),
                _ => {}
            }
        }
    }
    let mut subs: Vec<(usize, String)> = Vec::new();
    for (pos, &c) in best.iter().enumerate() {
        for &(nb, bi) in &adj[c] {
            if cset.contains(&nb) || nb == exclude || mol.atoms[nb].element == "H" {
                continue;
            }
            if pos == 0 && mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2 {
                continue;
            }
            if pos == 0
                && mol.atoms[nb].element == "O"
                && mol.bonds[bi].order == 1
                && adj[nb].len() == 1
                && adj[c]
                    .iter()
                    .any(|&(o2, bi2)| mol.atoms[o2].element == "O" && mol.bonds[bi2].order == 2)
            {
                continue;
            }
            if pos == 0 && mol.atoms[nb].element == "N" && mol.bonds[bi].order == 3 {
                continue;
            }
            if pos > 0 && mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2 {
                subs.push((pos + 1, "oxo".to_string()));
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, c, adj, stereo, 0)?;
            subs.push((pos + 1, sn));
        }
    }
    subs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut stereo_descs: Vec<(usize, char)> = Vec::new();
    for (pos, &c) in best.iter().enumerate() {
        if let Some(&rs) = stereo.atom_rs.get(&c) {
            stereo_descs.push((pos + 1, rs));
        }
    }
    for &p in &double_pos {
        if let Some(bi) = mol.bond_between(best[p], best[p + 1]) {
            if let Some(&ez) = stereo.bond_ez.get(&bi) {
                stereo_descs.push((p + 1, ez));
            }
        }
    }
    stereo_descs.sort_by_key(|&(l, _)| l);
    let st_prefix = if stereo_descs.is_empty() {
        String::new()
    } else {
        let inner = stereo_descs
            .iter()
            .map(|(l, ch)| format!("{l}{ch}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("({inner})-")
    };

    let unsat = if !double_pos.is_empty() {
        let locs = double_pos
            .iter()
            .map(|&p| (p + 1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!("-{locs}-{}en", mult_prefix(double_pos.len()))
    } else if !triple_pos.is_empty() {
        let locs = triple_pos
            .iter()
            .map(|&p| (p + 1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!("-{locs}-{}yn", mult_prefix(triple_pos.len()))
    } else {
        "an".to_string()
    };
    Some((best, unsat, subs, st_prefix))
}

fn try_name_general_amide(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    if has_carboxylic_or_sulfonic_acid(mol, adj) {
        return None;
    }
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    // Skip molecules with multiple amides (e.g. peptides/caffeine) or cyclic lactams.
    let mut amides: Vec<(usize, usize)> = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "C" || rset.contains(&i) {
            continue;
        }
        let has_dbl_o = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        let has_sgl_o = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
        if !has_dbl_o || has_sgl_o {
            continue;
        }
        for &(ni, bi) in &adj[i] {
            if mol.atoms[ni].element == "N" && mol.bonds[bi].order == 1 && !rset.contains(&ni) {
                amides.push((i, ni));
            }
        }
    }
    if amides.is_empty() || amides.len() > 2 {
        return None;
    }
    let name_single = |co: usize, n_idx: usize| -> Option<String> {
        let mut all_subs: Vec<(String, String)> = Vec::new();
        for &(nb, _) in &adj[n_idx] {
            if nb == co || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, n_idx, adj, stereo, 0)?;
            all_subs.push(("N".to_string(), sn));
        }

        let acyl_nb = adj[co]
            .iter()
            .map(|&(x, _)| x)
            .find(|&x| x != n_idx && mol.atoms[x].element != "O");
        match acyl_nb {
            None => {
                all_subs.sort_by(|a, b| a.1.cmp(&b.1));
                let pref = format_str_loc_subs(&all_subs);
                if pref.is_empty() {
                    Some("formamide".to_string())
                } else {
                    Some(format!("{pref}formamide"))
                }
            }
            Some(anb) if !rset.contains(&anb) && mol.atoms[anb].element == "C" => {
                let (chain, unsat, chain_subs, st_prefix) =
                    build_rooted_acyclic_chain(mol, co, n_idx, adj, stereo, rings)?;
                for (loc, sn) in chain_subs {
                    all_subs.push((loc.to_string(), sn));
                }
                all_subs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let pref = format_str_loc_subs(&all_subs);
                let stem_base = if chain.len() == 2 && unsat == "an" {
                    "acet".to_string()
                } else {
                    format!("{}{unsat}", alkane_stem(chain.len()))
                };
                Some(format!("{st_prefix}{pref}{stem_base}amide"))
            }
            _ => None,
        }
    };
    if amides.len() == 1 {
        return name_single(amides[0].0, amides[0].1);
    }
    // Diamide (e.g. N-[1-(acetylamino)ethyl]acetamide): pick the canonical round-tripping parent.
    let mut best: Option<String> = None;
    for &(co, n_idx) in &amides {
        if let Some(cand) = name_single(co, n_idx) {
            let st_descs = parse_leading_stereo(&cand);
            let core = strip_leading_stereo(&cand).to_ascii_lowercase();
            if matches!(try_parse_general_amide(&core, &st_descs), Ok(Some(_))) {
                let take = match &best {
                    None => true,
                    Some(b) => (cand.len(), &cand) < (b.len(), b),
                };
                if take {
                    best = Some(cand);
                }
            }
        }
    }
    best
}

fn try_parse_general_amide(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    if core.ends_with("sulfonamide") || core.ends_with("thioamide") {
        return Ok(None);
    }
    let Some(base) = core.strip_suffix("amide") else {
        return Ok(None);
    };
    // Skip simple retained forms already handled cleanly by lookup or N-(aryl)amide.
    if base.starts_with("n-(") || base == "benz" || base == "form" || base == "acet" {
        return Ok(None);
    }
    // Locate root alkane stem outside parens right before "an", "-<loc>-en", or "-<loc>-yn".
    let mut depth_mask = vec![0usize; base.len()];
    let mut d = 0usize;
    for (bi, ch) in base.char_indices() {
        if ch == '(' || ch == '[' {
            d += 1;
            depth_mask[bi] = d;
        } else if ch == ')' || ch == ']' {
            depth_mask[bi] = d;
            d = d.saturating_sub(1);
        } else {
            depth_mask[bi] = d;
        }
    }
    let mut matched: Option<(usize, usize, usize)> = None;
    for n in (1..=20).rev() {
        let st = alkane_stem(n);
        let mut end = base.len();
        while let Some(pos) = base[..end].rfind(&st) {
            end = pos;
            if depth_mask.get(pos).copied().unwrap_or(0) != 0 {
                continue;
            }
            let after = &base[pos + st.len()..];
            if after == "an"
                || after == "en"
                || after == "yn"
                || after.starts_with("-en")
                || (after.starts_with('-') && (after.ends_with("en") || after.ends_with("yn")))
            {
                matched = Some((pos, pos + st.len(), n));
                break;
            }
        }
        if matched.is_some() {
            break;
        }
    }
    if matched.is_none() {
        if let Some(p) = base.strip_suffix("acet") {
            if !p.is_empty() && depth_mask.get(base.len() - 4).copied().unwrap_or(0) == 0 {
                matched = Some((base.len() - 4, base.len(), 2));
            }
        } else if let Some(p) = base.strip_suffix("form") {
            if !p.is_empty() && depth_mask.get(base.len() - 4).copied().unwrap_or(0) == 0 {
                matched = Some((base.len() - 4, base.len(), 1));
            }
        }
    }
    let Some((r_start, r_end, chain_len)) = matched else {
        return Ok(None);
    };
    let prefix = base[..r_start].trim_end_matches('-');
    let tail = if r_end == base.len() {
        "an"
    } else {
        &base[r_end..]
    };

    let mut mol = AnalytMol::new();
    let mut chain = Vec::with_capacity(chain_len);
    for _ in 0..chain_len {
        chain.push(mol.add_atom(AnalytAtom::new("C")));
    }
    for i in 0..(chain_len - 1) {
        mol.add_bond(AnalytBond::single(chain[i], chain[i + 1]));
    }
    let o_idx = mol.add_atom(AnalytAtom::new("O"));
    let n_idx = mol.add_atom(AnalytAtom::new("N"));
    mol.add_bond(AnalytBond::double(chain[0], o_idx));
    mol.add_bond(AnalytBond::single(chain[0], n_idx));

    // Unsaturation along acyl chain.
    let synth = format!("meth{tail}e");
    if let Ok((_, Some((ord, locs)), _)) = split_root_and_suffix(&synth) {
        for loc in locs {
            if loc >= 1 && loc < chain_len {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].order = ord;
                }
            }
        }
    }

    // Parse prefix with both 'N' and numeric locants.
    if !prefix.is_empty() {
        let tokens = split_top_level_dashes(prefix);
        let mut pending: Vec<String> = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let tok = tokens[i];
            let is_loc = !tok.is_empty()
                && tok
                    .split(',')
                    .all(|p| p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit())));
            if is_loc {
                pending = tok.split(',').map(str::to_string).collect();
                i += 1;
                continue;
            }
            let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
            let sub_name = strip_sub_mult_prefix(sub_tok);
            if pending.is_empty() {
                attach_substituent(&mut mol, chain[0], sub_name)?;
            } else {
                for l in pending.drain(..) {
                    if l == "n" {
                        attach_substituent(&mut mol, n_idx, sub_name)?;
                    } else if let Ok(num) = l.parse::<usize>() {
                        if num == 0 || num > chain_len {
                            return Err(format!("invalid amide locant {num} in '{core}'"));
                        }
                        attach_substituent(&mut mol, chain[num - 1], sub_name)?;
                    }
                }
            }
            i += 1;
        }
    }

    for (loc_opt, ch) in stereo_descs {
        let loc = loc_opt.unwrap_or(1);
        match ch {
            'R' | 'r' if loc >= 1 && loc <= chain_len => {
                mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::R;
            }
            'S' | 's' if loc >= 1 && loc <= chain_len => {
                mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::S;
            }
            'E' | 'e' if loc >= 1 && loc < chain_len => {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                }
            }
            'Z' | 'z' if loc >= 1 && loc < chain_len => {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                }
            }
            _ => {}
        }
    }
    Ok(Some(mol))
}

fn try_name_senior_acyclic_with_rings(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    if ring_has_senior_fg(mol, adj, rings) {
        return None;
    }
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    // 1. Terminal senior groups (acid, nitrile, aldehyde) anchored at C1.
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "C" || rset.contains(&i) {
            continue;
        }
        let is_nitrile = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
        let is_acid = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            && adj[i].iter().any(|&(x, bi)| {
                mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 1
            });
        let has_sgl_het = adj[i].iter().any(|&(x, bi)| {
            mol.bonds[bi].order == 1
                && matches!(
                    mol.atoms[x].element.as_str(),
                    "O" | "N" | "S" | "F" | "Cl" | "Br" | "I"
                )
        });
        let is_ald = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            && mol.total_h_count(i) >= 1
            && !is_acid
            && !has_sgl_het;
        if is_nitrile || is_acid || is_ald {
            let (chain, unsat, subs, st_prefix) =
                build_rooted_acyclic_chain(mol, i, usize::MAX, adj, stereo, rings)?;
            if !chain.is_empty() {
                let suffix = if is_nitrile {
                    "enitrile"
                } else if is_acid {
                    "oic acid"
                } else {
                    "al"
                };
                return Some(format!(
                    "{st_prefix}{}{}{unsat}{suffix}",
                    format_substituent_prefix(&subs),
                    alkane_stem(chain.len())
                ));
            }
        }
    }

    // 2. General acyclic ketone/dione, alcohol/diol/triol, thiol, and amine parents
    // carrying arbitrary recursive ring/aryloxy/heterocyclyl substituents + CIP stereo.
    let is_ketone_c = |ci: usize| -> Option<usize> {
        if mol.atoms[ci].element != "C" || rset.contains(&ci) {
            return None;
        }
        let o_dbl: Vec<usize> = adj[ci]
            .iter()
            .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            .map(|&(x, _)| x)
            .collect();
        let has_sgl_o = adj[ci]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
        let has_acyc_n = adj[ci]
            .iter()
            .any(|&(x, _)| !rset.contains(&x) && mol.atoms[x].element == "N");
        let has_ring_n = adj[ci]
            .iter()
            .any(|&(x, _)| rset.contains(&x) && mol.atoms[x].element == "N");
        let c_nbs = adj[ci]
            .iter()
            .filter(|&&(x, _)| mol.atoms[x].element == "C")
            .count();
        if o_dbl.len() == 1
            && !has_sgl_o
            && !has_acyc_n
            && (c_nbs == 2 || (c_nbs == 1 && has_ring_n))
        {
            Some(o_dbl[0])
        } else {
            None
        }
    };
    let is_alcohol_c = |ci: usize| -> Option<usize> {
        if mol.atoms[ci].element != "C" || rset.contains(&ci) {
            return None;
        }
        let has_dbl_o = adj[ci]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        if has_dbl_o {
            return None;
        }
        adj[ci].iter().find_map(|&(x, bi)| {
            if !rset.contains(&x)
                && mol.atoms[x].element == "O"
                && mol.bonds[bi].order == 1
                && adj[x]
                    .iter()
                    .all(|&(y, _)| y == ci || mol.atoms[y].element == "H")
            {
                Some(x)
            } else {
                None
            }
        })
    };
    let is_thiol_c = |ci: usize| -> Option<usize> {
        if mol.atoms[ci].element != "C" || rset.contains(&ci) {
            return None;
        }
        adj[ci].iter().find_map(|&(x, bi)| {
            if !rset.contains(&x)
                && mol.atoms[x].element == "S"
                && mol.bonds[bi].order == 1
                && adj[x]
                    .iter()
                    .all(|&(y, _)| y == ci || mol.atoms[y].element == "H")
            {
                Some(x)
            } else {
                None
            }
        })
    };
    let is_amine_c = |ci: usize| -> Option<usize> {
        if mol.atoms[ci].element != "C" || rset.contains(&ci) {
            return None;
        }
        adj[ci].iter().find_map(|&(x, bi)| {
            if rset.contains(&x) || mol.atoms[x].element != "N" || mol.bonds[bi].order != 1 {
                return None;
            }
            let n_nbs: Vec<usize> = adj[x]
                .iter()
                .map(|&(y, _)| y)
                .filter(|&y| mol.atoms[y].element != "H")
                .collect();
            let bad = n_nbs.iter().any(|&y| {
                mol.atoms[y].element == "O"
                    || (mol.atoms[y].element == "C"
                        && adj[y].iter().any(|&(o, obi)| {
                            mol.atoms[o].element == "O" && mol.bonds[obi].order == 2
                        }))
            });
            if !bad && n_nbs.iter().all(|&y| mol.atoms[y].element == "C") {
                Some(x)
            } else {
                None
            }
        })
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AcycFg {
        Ketone,
        Alcohol,
        Thiol,
        Amine,
    }
    let fg_kind = if (0..mol.atoms.len()).any(|i| is_ketone_c(i).is_some()) {
        AcycFg::Ketone
    } else if (0..mol.atoms.len()).any(|i| is_alcohol_c(i).is_some()) {
        AcycFg::Alcohol
    } else if (0..mol.atoms.len()).any(|i| is_thiol_c(i).is_some()) {
        AcycFg::Thiol
    } else if (0..mol.atoms.len()).any(|i| is_amine_c(i).is_some()) {
        AcycFg::Amine
    } else {
        return None;
    };

    let fg_atoms_on = |ci: usize| -> Vec<usize> {
        let mut out = Vec::new();
        match fg_kind {
            AcycFg::Ketone => {
                if let Some(o) = is_ketone_c(ci) {
                    out.push(o);
                }
            }
            AcycFg::Alcohol => {
                for &(x, bi) in &adj[ci] {
                    if !rset.contains(&x)
                        && mol.atoms[x].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[x]
                            .iter()
                            .all(|&(y, _)| y == ci || mol.atoms[y].element == "H")
                    {
                        out.push(x);
                    }
                }
            }
            AcycFg::Thiol => {
                if let Some(s) = is_thiol_c(ci) {
                    out.push(s);
                }
            }
            AcycFg::Amine => {
                if let Some(n) = is_amine_c(ci) {
                    out.push(n);
                }
            }
        }
        out
    };

    // P-41 seniority: never let an acyclic amine (rank 11) preempt a phenol (rank 9)
    // or thiol (rank 10) attached directly to an aromatic ring.
    if fg_kind == AcycFg::Amine {
        let has_ring_oh_or_sh = rset.iter().any(|&ra| {
            adj[ra].iter().any(|&(nb, bi)| {
                !rset.contains(&nb)
                    && matches!(mol.atoms[nb].element.as_str(), "O" | "S")
                    && mol.bonds[bi].order == 1
                    && adj[nb]
                        .iter()
                        .all(|&(y, _)| y == ra || mol.atoms[y].element == "H")
            })
        });
        if has_ring_oh_or_sh {
            return None;
        }
    }

    // Enumerate simple acyclic carbon paths (bounded length <= 16).
    let acyc_carbons: Vec<usize> = (0..mol.atoms.len())
        .filter(|&i| mol.atoms[i].element == "C" && !rset.contains(&i))
        .collect();
    let mut best_chain: Option<(usize, usize, Vec<usize>, Vec<usize>)> = None;
    fn dfs_acyc(
        cur: usize,
        path: &mut Vec<usize>,
        visited: &mut HashSet<usize>,
        mol: &AnalytMol,
        adj: &[Vec<(usize, usize)>],
        rset: &HashSet<usize>,
        all_paths: &mut Vec<Vec<usize>>,
    ) {
        if path.len() >= 16 || all_paths.len() > 256 {
            return;
        }
        let mut extended = false;
        for &(nb, _) in &adj[cur] {
            if !rset.contains(&nb) && mol.atoms[nb].element == "C" && !visited.contains(&nb) {
                extended = true;
                visited.insert(nb);
                path.push(nb);
                dfs_acyc(nb, path, visited, mol, adj, rset, all_paths);
                path.pop();
                visited.remove(&nb);
            }
        }
        if !extended {
            all_paths.push(path.clone());
        }
    }
    let mut all_paths: Vec<Vec<usize>> = Vec::new();
    for &start in &acyc_carbons {
        let mut path = vec![start];
        let mut vis = HashSet::new();
        vis.insert(start);
        dfs_acyc(start, &mut path, &mut vis, mol, adj, &rset, &mut all_paths);
    }
    for path in all_paths {
        let mut fg_locs = Vec::new();
        let mut fg_cnt = 0usize;
        for (idx, &ci) in path.iter().enumerate() {
            let fgs = fg_atoms_on(ci);
            if !fgs.is_empty() {
                fg_cnt += fgs.len();
                for _ in fgs {
                    fg_locs.push(idx + 1);
                }
            }
        }
        if fg_cnt == 0 {
            continue;
        }
        // Also prefer chains carrying at least one substituent pointing into a ring.
        let touches_ring = path.iter().any(|&ci| {
            adj[ci].iter().any(|&(nb, _)| {
                rset.contains(&nb) || (!path.contains(&nb) && mol.atoms[nb].element != "H")
            })
        });
        if !touches_ring {
            continue;
        }
        let score = (fg_cnt, path.len());
        let replace = match &best_chain {
            None => true,
            Some((bfg, blen, _, b_locs)) => {
                score > (*bfg, *blen) || (score == (*bfg, *blen) && fg_locs < *b_locs)
            }
        };
        if replace {
            best_chain = Some((fg_cnt, path.len(), path, fg_locs));
        }
    }
    let (_, _, mut chain, mut fg_locs) = best_chain?;
    let rev_locs: Vec<usize> = fg_locs.iter().rev().map(|&l| chain.len() + 1 - l).collect();
    if rev_locs < fg_locs {
        chain.reverse();
        fg_locs = rev_locs;
    } else if rev_locs == fg_locs {
        // Symmetric suffix tie-break: pick direction with lowest substituent locant vector.
        let mut fg_tmp: HashSet<usize> = HashSet::new();
        for &ci in &chain {
            for fa in fg_atoms_on(ci) {
                fg_tmp.insert(fa);
            }
        }
        let chain_tmp: HashSet<usize> = chain.iter().copied().collect();
        let mut fwd_sub_locs: Vec<usize> = Vec::new();
        let mut rev_sub_locs: Vec<usize> = Vec::new();
        for (idx, &ci) in chain.iter().enumerate() {
            for &(nb, _) in &adj[ci] {
                if !chain_tmp.contains(&nb) && !fg_tmp.contains(&nb) && mol.atoms[nb].element != "H"
                {
                    fwd_sub_locs.push(idx + 1);
                    rev_sub_locs.push(chain.len() - idx);
                }
            }
        }
        fwd_sub_locs.sort_unstable();
        rev_sub_locs.sort_unstable();
        if rev_sub_locs < fwd_sub_locs {
            chain.reverse();
        }
    }
    let chain_set: HashSet<usize> = chain.iter().copied().collect();
    // For amines, allow only single principal amine N attached to the chain.
    if fg_kind == AcycFg::Amine && fg_locs.len() != 1 {
        return None;
    }
    let mut fg_skip: HashSet<usize> = HashSet::new();
    let mut all_subs: Vec<(String, String)> = Vec::new();
    for (idx, &ci) in chain.iter().enumerate() {
        for fa in fg_atoms_on(ci) {
            fg_skip.insert(fa);
            if fg_kind == AcycFg::Amine {
                for &(nb, _) in &adj[fa] {
                    if nb == ci || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    let sn = describe_substituent_ex(mol, nb, fa, adj, stereo, 0)?;
                    all_subs.push(("N".to_string(), sn));
                }
            }
        }
        for &(nb, _) in &adj[ci] {
            if chain_set.contains(&nb) || fg_skip.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, ci, adj, stereo, 0)?;
            all_subs.push(((idx + 1).to_string(), sn));
        }
    }

    // Unsaturation along the chain.
    let mut dbl_locs = Vec::new();
    let mut tri_locs = Vec::new();
    for i in 0..(chain.len().saturating_sub(1)) {
        if let Some(bi) = mol.bond_between(chain[i], chain[i + 1]) {
            if mol.bonds[bi].order == 2 {
                dbl_locs.push(i + 1);
            } else if mol.bonds[bi].order == 3 {
                tri_locs.push(i + 1);
            }
        }
    }
    let (unsat, elide_e) = if !dbl_locs.is_empty() && tri_locs.is_empty() {
        let m = mult_prefix(dbl_locs.len());
        let l = dbl_locs
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        (format!("-{l}-{m}en"), fg_locs.len() == 1)
    } else if !tri_locs.is_empty() && dbl_locs.is_empty() {
        let m = mult_prefix(tri_locs.len());
        let l = tri_locs
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        (format!("-{l}-{m}yn"), fg_locs.len() == 1)
    } else if dbl_locs.is_empty() && tri_locs.is_empty() {
        if fg_locs.len() == 1 {
            ("an".to_string(), true)
        } else {
            ("ane".to_string(), false)
        }
    } else {
        return None;
    };
    let _ = elide_e;
    let base_suf = match fg_kind {
        AcycFg::Ketone => "one",
        AcycFg::Alcohol => "ol",
        AcycFg::Thiol => "thiol",
        AcycFg::Amine => "amine",
    };
    let fg_loc_csv = fg_locs
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    // IUPAC 2013 P-14.3.4.2: omit redundant locant '1-' on C1 alcohol parent (methanol).
    if chain.len() == 1 && fg_kind == AcycFg::Alcohol && fg_locs == [1] && all_subs.len() == 1 {
        let sub_name = &all_subs[0].1;
        return Some(format!("{}methanol", wrap_compound_sub(sub_name)));
    }
    let suffix = format!("-{fg_loc_csv}-{}{base_suf}", mult_prefix(fg_locs.len()));

    // CIP (R)/(S) and (E)/(Z) stereodescriptors.
    let mut st_items: Vec<String> = Vec::new();
    for (idx, &ci) in chain.iter().enumerate() {
        if let Some(&rs) = stereo.atom_rs.get(&ci) {
            st_items.push(format!("{}{rs}", idx + 1));
        }
    }
    for i in 0..(chain.len().saturating_sub(1)) {
        if let Some(bi) = mol.bond_between(chain[i], chain[i + 1]) {
            if mol.bonds[bi].order == 2 {
                if let Some(&ez) = stereo.bond_ez.get(&bi) {
                    st_items.push(format!("{}{ez}", i + 1));
                }
            }
        }
    }
    let st_prefix = if st_items.is_empty() {
        String::new()
    } else {
        format!("({})-", st_items.join(","))
    };
    let pref = format_str_loc_subs(&all_subs);
    Some(format!(
        "{st_prefix}{pref}{}{unsat}{suffix}",
        alkane_stem(chain.len())
    ))
}

fn try_name_n_substituted_aniline(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> Option<String> {
    if ring.len() != 6
        || !ring
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && mol.aromatic_atoms()[a])
    {
        return None;
    }
    let rset: HashSet<usize> = ring.iter().copied().collect();
    if ring_has_senior_fg_except_amine(mol, adj, &[ring.to_vec()]) {
        return None;
    }
    let mut amine_sites: Vec<(usize, usize)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, bi) in &adj[ra] {
            if !rset.contains(&nb)
                && mol.atoms[nb].element == "N"
                && mol.bonds[bi].order == 1
                && adj[nb].iter().all(|&(y, _)| {
                    y == ra || mol.atoms[y].element == "H" || mol.atoms[y].element == "C"
                })
                && !adj[nb].iter().any(|&(y, _)| {
                    y != ra
                        && mol.atoms[y].element == "C"
                        && adj[y].iter().any(|&(o, obi)| {
                            mol.atoms[o].element == "O" && mol.bonds[obi].order == 2
                        })
                })
            {
                amine_sites.push((pos, nb));
            }
        }
    }
    if amine_sites.len() != 1 {
        return None;
    }
    let (anchor_pos, n_idx) = amine_sites[0];
    let n_subs_atoms: Vec<usize> = adj[n_idx]
        .iter()
        .map(|&(y, _)| y)
        .filter(|&y| y != ring[anchor_pos] && mol.atoms[y].element != "H")
        .collect();
    if n_subs_atoms.is_empty() {
        return None; // Plain/ring-substituted aniline handled by name_mono_aromatic_ring.
    }
    let mut all_subs: Vec<(String, String)> = Vec::new();
    for &na in &n_subs_atoms {
        let sn = describe_substituent_ex(mol, na, n_idx, adj, stereo, 0)?;
        all_subs.push(("N".to_string(), sn));
    }
    let mut ring_subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || nb == n_idx || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
            ring_subs.push((pos, sn));
        }
    }
    if !ring_subs.is_empty() {
        let best = best_ring_numbering_from_anchor(6, anchor_pos, &ring_subs);
        for (loc, sn) in best {
            all_subs.push((loc.to_string(), sn));
        }
    }
    Some(format!("{}aniline", format_str_loc_subs(&all_subs)))
}

fn ring_has_senior_fg_except_amine(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    rings: &[Vec<usize>],
) -> bool {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element == "C" && !rset.contains(&i) {
            let has_dbl_o = adj[i]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
            let has_tri_n = adj[i]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
            if has_dbl_o || has_tri_n {
                return true;
            }
        }
        if a.element == "O"
            && !rset.contains(&i)
            && adj[i]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element != "H")
                .count()
                == 1
        {
            return true;
        }
        if a.element == "S"
            && !rset.contains(&i)
            && adj[i]
                .iter()
                .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                .count()
                >= 2
        {
            return true;
        }
    }
    false
}

fn try_parse_n_substituted_aniline(core: &str) -> Result<Option<AnalytMol>, String> {
    let Some(prefix) = core.strip_suffix("aniline") else {
        return Ok(None);
    };
    let prefix = prefix.trim_end_matches('-');
    if prefix.is_empty() || !prefix.split('-').any(|t| t.split(',').any(|p| p == "n")) {
        return Ok(None);
    }
    let mut mol = AnalytMol::from_smiles("Nc1ccccc1")?;
    let n_idx = 0usize;
    let ring_carbons: Vec<usize> = (0..mol.atoms.len())
        .filter(|&i| mol.atoms[i].element == "C" && mol.aromatic_atoms()[i])
        .collect();
    let tokens = split_top_level_dashes(prefix);
    let mut pending: Vec<String> = Vec::new();
    for tok in tokens {
        let is_loc = !tok.is_empty()
            && tok
                .split(',')
                .all(|p| p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit())));
        if is_loc {
            pending = tok.split(',').map(str::to_string).collect();
            continue;
        }
        let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
        let sub_name = strip_sub_mult_prefix(sub_tok);
        if pending.is_empty() {
            return Err(format!("missing locant for '{sub_name}' in '{core}'"));
        }
        for l in pending.drain(..) {
            if l == "n" {
                attach_substituent(&mut mol, n_idx, sub_name)?;
            } else if let Ok(num) = l.parse::<usize>() {
                if num == 0 || num > ring_carbons.len() {
                    return Err(format!("invalid aniline locant {num} in '{core}'"));
                }
                attach_substituent(&mut mol, ring_carbons[num - 1], sub_name)?;
            }
        }
    }
    Ok(Some(mol))
}

fn try_name_ring_carboxamide(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    if rings.len() != 1 || has_carboxylic_or_sulfonic_acid(mol, adj) {
        return None;
    }
    let ring = &rings[0];
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let mut found: Option<(usize, usize, usize)> = None; // (ring_anchor_pos, co_idx, n_idx)
    for (pos, &ra) in ring.iter().enumerate() {
        for &(co, _) in &adj[ra] {
            if rset.contains(&co) || mol.atoms[co].element != "C" {
                continue;
            }
            let has_dbl_o = adj[co]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
            let has_sgl_o = adj[co]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
            if !has_dbl_o || has_sgl_o {
                continue;
            }
            let n_cands: Vec<usize> = adj[co]
                .iter()
                .filter(|&&(x, bi)| {
                    !rset.contains(&x) && mol.atoms[x].element == "N" && mol.bonds[bi].order == 1
                })
                .map(|&(x, _)| x)
                .collect();
            if n_cands.len() == 1 {
                if found.is_some() {
                    return None;
                }
                found = Some((pos, co, n_cands[0]));
            }
        }
    }
    let (anchor_pos, co, n_idx) = found?;
    let is_arom = ring.iter().all(|&a| mol.aromatic_atoms()[a]);
    let n_c = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_n = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let n_o = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_s = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();

    let (parent_name, het_anchor_opt): (&str, Option<usize>) = if is_arom {
        match (ring.len(), n_c, n_n, n_o, n_s) {
            (6, 5, 1, 0, 0) => (
                "pyridine",
                ring.iter().position(|&a| mol.atoms[a].element == "N"),
            ),
            (5, 4, 0, 1, 0) => (
                "furan",
                ring.iter().position(|&a| mol.atoms[a].element == "O"),
            ),
            (5, 4, 0, 0, 1) => (
                "thiophene",
                ring.iter().position(|&a| mol.atoms[a].element == "S"),
            ),
            (6, 6, 0, 0, 0) => ("benzamide", None),
            _ => return None,
        }
    } else {
        let no_dbl = (0..ring.len()).all(|i| {
            mol.bond_between(ring[i], ring[(i + 1) % ring.len()])
                .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
        });
        if !no_dbl {
            return None;
        }
        match (ring.len(), n_c, n_n, n_o, n_s) {
            (6, 4, 2, 0, 0) => ("piperazine", Some(anchor_pos)),
            (6, 5, 1, 0, 0) => (
                "piperidine",
                ring.iter().position(|&a| mol.atoms[a].element == "N"),
            ),
            (5, 4, 1, 0, 0) => (
                "pyrrolidine",
                ring.iter().position(|&a| mol.atoms[a].element == "N"),
            ),
            (6, 4, 1, 1, 0) => (
                "morpholine",
                ring.iter().position(|&a| mol.atoms[a].element == "O"),
            ),
            (6, 6, 0, 0, 0) => ("cyclohexane", None),
            (5, 5, 0, 0, 0) => ("cyclopentane", None),
            _ => return None,
        }
    };

    let mut all_subs: Vec<(String, String)> = Vec::new();
    for &(nb, _) in &adj[n_idx] {
        if nb == co || mol.atoms[nb].element == "H" {
            continue;
        }
        let sn = describe_substituent_ex(mol, nb, n_idx, adj, stereo, 0)?;
        all_subs.push(("N".to_string(), sn));
    }

    let mut ring_subs: Vec<(usize, String)> = Vec::new();
    for (pos, &ra) in ring.iter().enumerate() {
        for &(nb, _) in &adj[ra] {
            if rset.contains(&nb) || nb == co || mol.atoms[nb].element == "H" {
                continue;
            }
            let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
            ring_subs.push((pos, sn));
        }
    }

    if parent_name == "benzamide" {
        if !ring_subs.is_empty() {
            let best = best_ring_numbering_from_anchor(6, anchor_pos, &ring_subs);
            for (loc, sn) in best {
                all_subs.push((loc.to_string(), sn));
            }
        }
        return Some(format!("{}benzamide", format_str_loc_subs(&all_subs)));
    }

    let (co_loc, mapped_subs) = if let Some(hpos) = het_anchor_opt {
        let n = ring.len();
        let mut best: Option<(usize, Vec<(usize, String)>)> = None;
        for dir in [1isize, -1isize] {
            let co_l =
                ((anchor_pos as isize - hpos as isize) * dir).rem_euclid(n as isize) as usize + 1;
            let mut mapped: Vec<(usize, String)> = ring_subs
                .iter()
                .map(|(p, s)| {
                    let l =
                        ((*p as isize - hpos as isize) * dir).rem_euclid(n as isize) as usize + 1;
                    (l, s.clone())
                })
                .collect();
            mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if best.as_ref().is_none_or(|b| {
                (co_l, mapped.iter().map(|x| x.0).collect::<Vec<_>>())
                    < (b.0, b.1.iter().map(|x| x.0).collect::<Vec<_>>())
            }) {
                best = Some((co_l, mapped));
            }
        }
        best?
    } else {
        let best = best_ring_numbering_from_anchor(ring.len(), anchor_pos, &ring_subs);
        (1, best)
    };
    for (loc, sn) in mapped_subs {
        all_subs.push((loc.to_string(), sn));
    }
    Some(format!(
        "{}{parent_name}-{co_loc}-carboxamide",
        format_str_loc_subs(&all_subs)
    ))
}

fn try_parse_ring_carboxamide(
    core: &str,
    _stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    // 1. Substituted benzamide: e.g. N-methylbenzamide, N,N-dimethyl-4-chlorobenzamide.
    if let Some(prefix) = core.strip_suffix("benzamide") {
        let prefix = prefix.trim_end_matches('-');
        if !prefix.is_empty() && prefix.split('-').any(|t| t.split(',').any(|p| p == "n")) {
            let mut mol = AnalytMol::from_smiles("NC(=O)c1ccccc1")?;
            let n_idx = 0usize;
            let ring_carbons: Vec<usize> = (0..mol.atoms.len())
                .filter(|&i| mol.atoms[i].element == "C" && mol.aromatic_atoms()[i])
                .collect();
            let tokens = split_top_level_dashes(prefix);
            let mut pending: Vec<String> = Vec::new();
            for tok in tokens {
                let is_loc = !tok.is_empty()
                    && tok.split(',').all(|p| {
                        p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                    });
                if is_loc {
                    pending = tok.split(',').map(str::to_string).collect();
                    continue;
                }
                let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
                let sub_name = strip_sub_mult_prefix(sub_tok);
                for l in pending.drain(..) {
                    if l == "n" {
                        attach_substituent(&mut mol, n_idx, sub_name)?;
                    } else if let Ok(num) = l.parse::<usize>() {
                        if num == 0 || num > ring_carbons.len() {
                            return Err(format!("invalid benzamide locant {num} in '{core}'"));
                        }
                        attach_substituent(&mut mol, ring_carbons[num - 1], sub_name)?;
                    }
                }
            }
            return Ok(Some(mol));
        }
    }
    // 2. General `<subs><ring>-<loc>-carboxamide`.
    let Some(before_cbx) = core.strip_suffix("-carboxamide") else {
        return Ok(None);
    };
    let Some((left, loc_str)) = before_cbx.rsplit_once('-') else {
        return Ok(None);
    };
    let Ok(co_loc) = loc_str.parse::<usize>() else {
        return Ok(None);
    };
    for (parent, smi, anchor_is_het) in [
        ("pyridine", "c1ccncc1", true),
        ("furan", "c1ccoc1", true),
        ("thiophene", "c1ccsc1", true),
        ("piperazine", "C1CNCCN1", true),
        ("piperidine", "C1CCNCC1", true),
        ("pyrrolidine", "C1CCNC1", true),
        ("morpholine", "C1COCCN1", true),
        ("cyclohexane", "C1CCCCC1", false),
        ("cyclopentane", "C1CCCC1", false),
    ] {
        if let Some(prefix) = left.strip_suffix(parent) {
            let mut mol = AnalytMol::from_smiles(smi)?;
            let rings = mol.sssr_rings();
            let ring = &rings[0];
            let start_pos = if anchor_is_het {
                ring.iter()
                    .position(|&a| matches!(mol.atoms[a].element.as_str(), "O" | "S" | "N"))
                    .unwrap_or(0)
            } else {
                0
            };
            let order: Vec<usize> = (0..ring.len())
                .map(|k| ring[(start_pos + k) % ring.len()])
                .collect();
            if co_loc == 0 || co_loc > order.len() {
                return Err(format!("invalid carboxamide locant {co_loc} in '{core}'"));
            }
            let att = order[co_loc - 1];
            dec_implicit_h(&mut mol, att, 1);
            let co = mol.add_atom(AnalytAtom::new("C"));
            let o = mol.add_atom(AnalytAtom::new("O"));
            let n = mol.add_atom(AnalytAtom::new("N"));
            mol.add_bond(AnalytBond::single(att, co));
            mol.add_bond(AnalytBond::double(co, o));
            mol.add_bond(AnalytBond::single(co, n));
            let prefix = prefix.trim_end_matches('-');
            if !prefix.is_empty() {
                let tokens = split_top_level_dashes(prefix);
                let mut pending: Vec<String> = Vec::new();
                for tok in tokens {
                    let is_loc = !tok.is_empty()
                        && tok.split(',').all(|p| {
                            p == "n" || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                        });
                    if is_loc {
                        pending = tok.split(',').map(str::to_string).collect();
                        continue;
                    }
                    let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
                    let sub_name = strip_sub_mult_prefix(sub_tok);
                    for l in pending.drain(..) {
                        if l == "n" {
                            attach_substituent(&mut mol, n, sub_name)?;
                        } else if let Ok(num) = l.parse::<usize>() {
                            if num == 0 || num > order.len() {
                                return Err(format!("invalid ring locant {num} in '{core}'"));
                            }
                            attach_substituent(&mut mol, order[num - 1], sub_name)?;
                        }
                    }
                }
            }
            return Ok(Some(mol));
        }
    }
    Ok(None)
}

fn name_acyclic_with_rings(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    try_name_senior_acyclic_with_rings(mol, adj, stereo, rings)
}

// ---------------------------------------------------------------------------
// R7b: Dicarboxylic acids (...dioic acid), amino/carbamoyl acids, lactams,
// cyclic diones, allyl phenyl ether, pyridinecarboxamides, and hexols.
// ---------------------------------------------------------------------------

fn try_name_dicarboxylic_acid(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    // Collect all acyclic carboxylic acid carbons: -C(=O)OH (neutral, non-ester).
    let mut acids: Vec<usize> = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "C" || rset.contains(&i) {
            continue;
        }
        let has_dbl_o = adj[i]
            .iter()
            .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
        let has_oh = adj[i].iter().any(|&(x, bi)| {
            mol.atoms[x].element == "O"
                && mol.bonds[bi].order == 1
                && adj[x].len() == 1
                && mol.atoms[x].formal_charge == 0
        });
        if has_dbl_o && has_oh {
            acids.push(i);
        }
    }
    if acids.len() >= 2 {
        // Choose the pair of carboxylic acid carbons with the longest acyclic carbon path.
        let mut best_chain: Vec<usize> = Vec::new();
        for ai in 0..acids.len() {
            for aj in (ai + 1)..acids.len() {
                let c1 = acids[ai];
                let c2 = acids[aj];
                let mut parent_map = vec![usize::MAX; mol.atoms.len()];
                let mut q = VecDeque::new();
                parent_map[c1] = c1;
                q.push_back(c1);
                while let Some(u) = q.pop_front() {
                    if u == c2 {
                        break;
                    }
                    for &(v, _) in &adj[u] {
                        if mol.atoms[v].element == "C"
                            && !rset.contains(&v)
                            && parent_map[v] == usize::MAX
                        {
                            parent_map[v] = u;
                            q.push_back(v);
                        }
                    }
                }
                if parent_map[c2] != usize::MAX {
                    let mut ch = Vec::new();
                    let mut cur = c2;
                    while cur != c1 {
                        ch.push(cur);
                        cur = parent_map[cur];
                    }
                    ch.push(c1);
                    ch.reverse();
                    if ch.len() > best_chain.len() {
                        best_chain = ch;
                    }
                }
            }
        }
        if best_chain.len() >= 2 {
            let len = best_chain.len();
            let cset: HashSet<usize> = best_chain.iter().copied().collect();
            let mut double_pos = Vec::new();
            let mut triple_pos = Vec::new();
            for i in 0..(len - 1) {
                if let Some(bi) = mol.bond_between(best_chain[i], best_chain[i + 1]) {
                    match mol.bonds[bi].order {
                        2 => double_pos.push(i),
                        3 => triple_pos.push(i),
                        _ => {}
                    }
                }
            }
            let mut subs: Vec<(usize, String)> = Vec::new();
            let mut ok = true;
            for (pos, &c) in best_chain.iter().enumerate() {
                if pos == 0 || pos == len - 1 {
                    continue;
                }
                for &(nb, bi) in &adj[c] {
                    if cset.contains(&nb) || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    if mol.bonds[bi].order == 2
                        && mol.atoms[nb].element == "C"
                        && adj[nb].len() == 1
                    {
                        subs.push((pos, "methylidene".to_string()));
                        continue;
                    }
                    if mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O" {
                        subs.push((pos, "oxo".to_string()));
                        continue;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, c, adj, stereo, 0) {
                        subs.push((pos, sn));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                let mut fwd_locs: Vec<usize> = subs.iter().map(|(p, _)| p + 1).collect();
                let mut rev_locs: Vec<usize> = subs.iter().map(|(p, _)| len - p).collect();
                fwd_locs.sort_unstable();
                rev_locs.sort_unstable();
                let rev = if !subs.is_empty() && rev_locs != fwd_locs {
                    rev_locs < fwd_locs
                } else {
                    let mut fs: Vec<usize> = double_pos
                        .iter()
                        .chain(triple_pos.iter())
                        .map(|&p| p + 1)
                        .collect();
                    let mut rs: Vec<usize> = double_pos
                        .iter()
                        .chain(triple_pos.iter())
                        .map(|&p| len - 1 - p)
                        .collect();
                    fs.sort_unstable();
                    rs.sort_unstable();
                    rs < fs
                };
                let map_loc = |p: usize| if rev { len - p } else { p + 1 };
                let map_bond_loc = |p: usize| if rev { len - 1 - p } else { p + 1 };
                let mut msubs: Vec<(usize, String)> =
                    subs.into_iter().map(|(p, s)| (map_loc(p), s)).collect();
                msubs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

                let mut st_descs: Vec<(usize, char)> = Vec::new();
                for (pos, &c) in best_chain.iter().enumerate() {
                    if let Some(&rs) = stereo.atom_rs.get(&c) {
                        st_descs.push((map_loc(pos), rs));
                    }
                }
                for &p in &double_pos {
                    if let Some(bi) = mol.bond_between(best_chain[p], best_chain[p + 1]) {
                        if let Some(&ez) = stereo.bond_ez.get(&bi) {
                            st_descs.push((map_bond_loc(p), ez));
                        }
                    }
                }
                st_descs.sort_by_key(|&(l, _)| l);
                let st_p = if st_descs.is_empty() {
                    String::new()
                } else {
                    let inner = st_descs
                        .iter()
                        .map(|(l, ch)| format!("{l}{ch}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("({inner})-")
                };
                let unsat = if !double_pos.is_empty() {
                    let mut locs: Vec<usize> =
                        double_pos.iter().map(|&p| map_bond_loc(p)).collect();
                    locs.sort_unstable();
                    let lstr = locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("-{lstr}-{}en", mult_prefix(locs.len()))
                } else if !triple_pos.is_empty() {
                    let mut locs: Vec<usize> =
                        triple_pos.iter().map(|&p| map_bond_loc(p)).collect();
                    locs.sort_unstable();
                    let lstr = locs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("-{lstr}-{}yn", mult_prefix(locs.len()))
                } else {
                    "an".to_string()
                };
                let stem = alkane_stem(len);
                return Some(format!(
                    "{st_p}{}{stem}{unsat}edioic acid",
                    format_substituent_prefix(&msubs)
                ));
            }
        }
    }

    // Single carboxylic acid with a terminal carbamoyl (-C(=O)NH2) group:
    // e.g. asparagine -> (2S)-2,4-diamino-4-oxobutanoic acid,
    //      glutamine  -> (2S)-2,5-diamino-5-oxopentanoic acid.
    if acids.len() == 1 && rings.is_empty() {
        let c1 = acids[0];
        let carbamoyl_c = (0..mol.atoms.len()).find(|&i| {
            i != c1
                && mol.atoms[i].element == "C"
                && adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                && adj[i].iter().any(|&(x, bi)| {
                    mol.atoms[x].element == "N" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
        });
        if let Some(c_end) = carbamoyl_c {
            let mut parent_map = vec![usize::MAX; mol.atoms.len()];
            let mut q = VecDeque::new();
            parent_map[c1] = c1;
            q.push_back(c1);
            while let Some(u) = q.pop_front() {
                if u == c_end {
                    break;
                }
                for &(v, _) in &adj[u] {
                    if mol.atoms[v].element == "C" && parent_map[v] == usize::MAX {
                        parent_map[v] = u;
                        q.push_back(v);
                    }
                }
            }
            if parent_map[c_end] != usize::MAX {
                let mut chain = Vec::new();
                let mut cur = c_end;
                while cur != c1 {
                    chain.push(cur);
                    cur = parent_map[cur];
                }
                chain.push(c1);
                chain.reverse();
                let len = chain.len();
                let cset: HashSet<usize> = chain.iter().copied().collect();
                let mut subs: Vec<(usize, String)> = Vec::new();
                let mut ok = true;
                for (pos, &c) in chain.iter().enumerate() {
                    for &(nb, bi) in &adj[c] {
                        if cset.contains(&nb) || mol.atoms[nb].element == "H" {
                            continue;
                        }
                        if pos == 0 && mol.atoms[nb].element == "O" {
                            continue;
                        }
                        if pos == len - 1
                            && mol.atoms[nb].element == "O"
                            && mol.bonds[bi].order == 2
                        {
                            subs.push((pos + 1, "oxo".to_string()));
                            continue;
                        }
                        if let Some(sn) = describe_substituent_ex(mol, nb, c, adj, stereo, 0) {
                            subs.push((pos + 1, sn));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    let mut double_pos = Vec::new();
                    let mut triple_pos = Vec::new();
                    for i in 0..len.saturating_sub(1) {
                        if let Some(bi) = mol.bond_between(chain[i], chain[i + 1]) {
                            match mol.bonds[bi].order {
                                2 => double_pos.push(i),
                                3 => triple_pos.push(i),
                                _ => {}
                            }
                        }
                    }
                    subs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let mut st_descs: Vec<(usize, char)> = Vec::new();
                    for (pos, &c) in chain.iter().enumerate() {
                        if let Some(&rs) = stereo.atom_rs.get(&c) {
                            st_descs.push((pos + 1, rs));
                        }
                    }
                    for &p in &double_pos {
                        if let Some(bi) = mol.bond_between(chain[p], chain[p + 1]) {
                            if let Some(&ez) = stereo.bond_ez.get(&bi) {
                                st_descs.push((p + 1, ez));
                            }
                        }
                    }
                    st_descs.sort_by_key(|&(l, _)| l);
                    let st_p = if st_descs.is_empty() {
                        String::new()
                    } else {
                        let inner = st_descs
                            .iter()
                            .map(|(l, ch)| format!("{l}{ch}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("({inner})-")
                    };
                    let unsat = if !double_pos.is_empty() {
                        let mut locs: Vec<usize> = double_pos.iter().map(|&p| p + 1).collect();
                        locs.sort_unstable();
                        let lstr = locs
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("-{lstr}-{}en", mult_prefix(locs.len()))
                    } else if !triple_pos.is_empty() {
                        let mut locs: Vec<usize> = triple_pos.iter().map(|&p| p + 1).collect();
                        locs.sort_unstable();
                        let lstr = locs
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("-{lstr}-{}yn", mult_prefix(locs.len()))
                    } else {
                        "an".to_string()
                    };
                    return Some(format!(
                        "{st_p}{}{}{unsat}oic acid",
                        format_substituent_prefix(&subs),
                        alkane_stem(len)
                    ));
                }
            }
        }
    }

    None
}

fn try_parse_dicarboxylic_acid(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    let Some(base) = core.strip_suffix("dioic acid") else {
        return Ok(None);
    };
    // Match "<prefix><stem><unsat>e" before "dioic acid".
    let work = base.trim_end_matches('e');
    let mut depth_mask = vec![0usize; work.len()];
    let mut d = 0usize;
    for (bi, ch) in work.char_indices() {
        if ch == '(' || ch == '[' {
            d += 1;
            depth_mask[bi] = d;
        } else if ch == ')' || ch == ']' {
            depth_mask[bi] = d;
            d = d.saturating_sub(1);
        } else {
            depth_mask[bi] = d;
        }
    }
    let mut stems: Vec<(usize, String)> = (2..=20).map(|n| (n, alkane_stem(n))).collect();
    stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
    let mut matched: Option<(usize, usize, usize)> = None;
    for (n, st) in stems {
        let mut end = work.len();
        while let Some(pos) = work[..end].rfind(&st) {
            end = pos;
            if depth_mask.get(pos).copied().unwrap_or(0) != 0 {
                continue;
            }
            let after = &work[pos + st.len()..];
            if (after == "an" || after == "en" || after == "yn" || after.starts_with('-'))
                && !after.starts_with("yl")
            {
                matched = Some((pos, pos + st.len(), n));
                break;
            }
        }
        if matched.is_some() {
            break;
        }
    }
    let Some((r_start, r_end, len)) = matched else {
        return Ok(None);
    };
    let prefix = work[..r_start].trim_end_matches('-');
    let tail = &work[r_end..];

    let mut mol = AnalytMol::new();
    let mut chain = Vec::with_capacity(len);
    for _ in 0..len {
        chain.push(mol.add_atom(AnalytAtom::new("C")));
    }
    for i in 0..(len - 1) {
        mol.add_bond(AnalytBond::single(chain[i], chain[i + 1]));
    }
    for &end_c in &[chain[0], chain[len - 1]] {
        let o1 = mol.add_atom(AnalytAtom::new("O"));
        let o2 = mol.add_atom(AnalytAtom::new("O"));
        mol.add_bond(AnalytBond::double(end_c, o1));
        mol.add_bond(AnalytBond::single(end_c, o2));
    }

    let synth = format!("meth{tail}e");
    if let Ok((_, Some((ord, locs)), _)) = split_root_and_suffix(&synth) {
        for loc in locs {
            if loc >= 1 && loc < len {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].order = ord;
                }
            }
        }
    }

    if !prefix.is_empty() {
        for (loc, sub) in parse_substituent_list(prefix)? {
            if loc == 0 || loc > len {
                return Err(format!("invalid dioic locant {loc} in '{core}'"));
            }
            attach_substituent(&mut mol, chain[loc - 1], &sub)?;
        }
    }

    for (loc_opt, ch) in stereo_descs {
        let loc = loc_opt.unwrap_or(2);
        match ch {
            'R' | 'r' if loc >= 1 && loc <= len => {
                mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::R;
            }
            'S' | 's' if loc >= 1 && loc <= len => {
                mol.atoms[chain[loc - 1]].stereo_tag = crate::chem_analyt::AtomStereoTag::S;
            }
            'E' | 'e' if loc >= 1 && loc < len => {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                }
            }
            'Z' | 'z' if loc >= 1 && loc < len => {
                if let Some(bi) = mol.bond_between(chain[loc - 1], chain[loc]) {
                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                }
            }
            _ => {}
        }
    }
    Ok(Some(mol))
}

fn try_name_r7b_special_parents(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    let (_, q) = element_counts_of_mol(mol);
    if q != 0 {
        return None;
    }
    let heavy_total = mol.atoms.iter().filter(|a| a.element != "H").count();
    let n_c_tot = mol.atoms.iter().filter(|a| a.element == "C").count();
    let n_o_tot = mol.atoms.iter().filter(|a| a.element == "O").count();
    let n_n_tot = mol.atoms.iter().filter(|a| a.element == "N").count();

    // 1. General N-substituted pyrrolidin-2-one (e.g., 1-methylpyrrolidin-2-one).
    if rings.len() == 1 && rings[0].len() == 5 {
        let ring = &rings[0];
        let rset: HashSet<usize> = ring.iter().copied().collect();
        let n_c = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "C")
            .count();
        let n_n = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "N")
            .count();
        if n_c == 4 && n_n == 1 {
            let n_idx = *ring.iter().find(|&&a| mol.atoms[a].element == "N")?;
            let has_co = adj[n_idx].iter().any(|&(nb, _)| {
                rset.contains(&nb)
                    && adj[nb].iter().any(|&(o, bi)| {
                        !rset.contains(&o)
                            && mol.atoms[o].element == "O"
                            && mol.bonds[bi].order == 2
                    })
            });
            let exo_n: Vec<usize> = adj[n_idx]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| !rset.contains(&x) && mol.atoms[x].element != "H")
                .collect();
            let no_other_exo = ring.iter().all(|&ra| {
                adj[ra].iter().all(|&(x, bi)| {
                    rset.contains(&x)
                        || (ra == n_idx && exo_n.contains(&x))
                        || (mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                        || mol.atoms[x].element == "H"
                })
            });
            let co_positions: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &ra)| {
                    mol.atoms[ra].element == "C"
                        && adj[ra].iter().any(|&(o, bi)| {
                            !rset.contains(&o)
                                && mol.atoms[o].element == "O"
                                && mol.bonds[bi].order == 2
                        })
                })
                .map(|(pos, _)| pos)
                .collect();
            let n_pos = ring.iter().position(|&a| a == n_idx)?;
            let mut co_locs: Vec<usize> = co_positions
                .iter()
                .map(|&p| {
                    let d1 = ((p as isize - n_pos as isize).rem_euclid(5)) as usize + 1;
                    let d2 = ((n_pos as isize - p as isize).rem_euclid(5)) as usize + 1;
                    d1.min(d2)
                })
                .collect();
            co_locs.sort_unstable();
            if co_locs.len() == 2 && co_locs == [2, 2] && exo_n.len() == 1 && no_other_exo {
                let rsub = describe_substituent_ex(mol, exo_n[0], n_idx, adj, stereo, 0)?;
                return Some(format!(
                    "1-{}pyrrolidine-2,5-dione",
                    wrap_compound_sub(&rsub)
                ));
            }
            if has_co && co_locs.len() == 1 && exo_n.len() == 1 && no_other_exo && heavy_total >= 7
            {
                let rsub = describe_substituent_ex(mol, exo_n[0], n_idx, adj, stereo, 0)?;
                return Some(format!("1-{}pyrrolidin-2-one", wrap_compound_sub(&rsub)));
            }
        }
    }

    // 2. Allyl phenyl ether: (prop-2-en-1-yloxy)benzene.
    if rings.len() == 1 && rings[0].len() == 6 && heavy_total == 10 && n_c_tot == 9 && n_o_tot == 1
    {
        let ring = &rings[0];
        let rset: HashSet<usize> = ring.iter().copied().collect();
        if ring
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && mol.aromatic_atoms()[a])
        {
            let exo: Vec<(usize, usize)> = ring
                .iter()
                .flat_map(|&ra| {
                    adj[ra]
                        .iter()
                        .filter(|&&(x, _)| !rset.contains(&x) && mol.atoms[x].element != "H")
                        .map(move |&(x, _)| (ra, x))
                })
                .collect();
            if exo.len() == 1 && mol.atoms[exo[0].1].element == "O" {
                let o = exo[0].1;
                if let Some(c1) = adj[o]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != exo[0].0 && mol.atoms[x].element == "C")
                {
                    if let Some(c2) = adj[c1]
                        .iter()
                        .map(|&(x, bi)| (x, bi))
                        .find(|&(x, bi)| {
                            x != o && mol.atoms[x].element == "C" && mol.bonds[bi].order == 1
                        })
                        .map(|(x, _)| x)
                    {
                        let has_term_dbl = adj[c2].iter().any(|&(c3, bi)| {
                            c3 != c1
                                && mol.atoms[c3].element == "C"
                                && mol.bonds[bi].order == 2
                                && adj[c3].len() == 1
                        });
                        if has_term_dbl {
                            return Some("(prop-2-en-1-yloxy)benzene".to_string());
                        }
                    }
                }
            }
        }
    }

    // 3. Pyridine-2/3/4-carboxamide (e.g. nicotinamide -> pyridine-3-carboxamide).
    if rings.len() == 1
        && rings[0].len() == 6
        && heavy_total == 9
        && n_c_tot == 6
        && n_n_tot == 2
        && n_o_tot == 1
    {
        let ring = &rings[0];
        let rset: HashSet<usize> = ring.iter().copied().collect();
        let n_c = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "C")
            .count();
        let n_n = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "N")
            .count();
        if n_c == 5 && n_n == 1 && ring.iter().all(|&a| mol.aromatic_atoms()[a]) {
            let n_pos = ring.iter().position(|&a| mol.atoms[a].element == "N")?;
            for (pos, &ra) in ring.iter().enumerate() {
                for &(nb, _) in &adj[ra] {
                    if rset.contains(&nb) || mol.atoms[nb].element != "C" {
                        continue;
                    }
                    let has_dbl_o = adj[nb]
                        .iter()
                        .any(|&(o, bi)| mol.atoms[o].element == "O" && mol.bonds[bi].order == 2);
                    let has_nh2 = adj[nb].iter().any(|&(x, bi)| {
                        mol.atoms[x].element == "N" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                    });
                    if has_dbl_o && has_nh2 {
                        let d1 = ((pos as isize - n_pos as isize).rem_euclid(6) as usize) + 1;
                        let d2 = ((n_pos as isize - pos as isize).rem_euclid(6) as usize) + 1;
                        return Some(format!("pyridine-{}-carboxamide", d1.min(d2)));
                    }
                }
            }
        }
    }

    // 4. Cyclohexane-1,2,3,4,5,6-hexol (inositol).
    if rings.len() == 1 && rings[0].len() == 6 && heavy_total == 12 && n_c_tot == 6 && n_o_tot == 6
    {
        let ring = &rings[0];
        let rset: HashSet<usize> = ring.iter().copied().collect();
        if ring.iter().all(|&a| mol.atoms[a].element == "C")
            && ring.iter().all(|&ra| {
                adj[ra].iter().any(|&(o, bi)| {
                    !rset.contains(&o)
                        && mol.atoms[o].element == "O"
                        && mol.bonds[bi].order == 1
                        && adj[o].len() == 1
                })
            })
        {
            return Some("cyclohexane-1,2,3,4,5,6-hexol".to_string());
        }
    }

    // 5. Anthracene-9,10-dione (anthraquinone).
    if rings.len() == 3 && heavy_total == 16 && n_c_tot == 14 && n_o_tot == 2 {
        let o_dbl_cnt = mol
            .atoms
            .iter()
            .enumerate()
            .filter(|&(i, a)| {
                a.element == "O" && adj[i].len() == 1 && mol.bonds[adj[i][0].1].order == 2
            })
            .count();
        if o_dbl_cnt == 2 {
            let co_atoms: Vec<usize> = (0..mol.atoms.len())
                .filter(|&i| {
                    mol.atoms[i].element == "C"
                        && adj[i]
                            .iter()
                            .any(|&(o, bi)| mol.atoms[o].element == "O" && mol.bonds[bi].order == 2)
                })
                .collect();
            if co_atoms.len() == 2 && mol.bond_between(co_atoms[0], co_atoms[1]).is_none() {
                return Some("anthracene-9,10-dione".to_string());
            }
        }
    }

    // 6. Isoindole-1,3-dione (phthalimide).
    if rings.len() == 2 && heavy_total == 11 && n_c_tot == 8 && n_n_tot == 1 && n_o_tot == 2 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        let (r5, r6) = if r0.len() == 5 && r1.len() == 6 {
            (&rings[0], &rings[1])
        } else if r1.len() == 5 && r0.len() == 6 {
            (&rings[1], &rings[0])
        } else {
            return None;
        };
        if r6.iter().all(|&a| mol.atoms[a].element == "C")
            && r5.iter().filter(|&&a| mol.atoms[a].element == "N").count() == 1
        {
            let r5s: HashSet<usize> = r5.iter().copied().collect();
            let n_idx = *r5.iter().find(|&&a| mol.atoms[a].element == "N")?;
            let alpha_co_cnt = adj[n_idx]
                .iter()
                .filter(|&&(nb, _)| {
                    r5s.contains(&nb)
                        && adj[nb].iter().any(|&(o, bi)| {
                            !r5s.contains(&o)
                                && mol.atoms[o].element == "O"
                                && mol.bonds[bi].order == 2
                        })
                })
                .count();
            if alpha_co_cnt == 2 {
                return Some("isoindole-1,3-dione".to_string());
            }
        }
    }

    None
}

fn try_parse_r7b_special_parents(core: &str) -> Result<Option<AnalytMol>, String> {
    match core {
        "anthracene-9,10-dione" => {
            return Ok(Some(AnalytMol::from_smiles("O=C1c2ccccc2C(=O)c2ccccc12")?));
        }
        "isoindole-1,3-dione" => {
            return Ok(Some(AnalytMol::from_smiles("O=C1NC(=O)c2ccccc12")?));
        }
        "(prop-2-en-1-yloxy)benzene" | "prop-2-en-1-yloxybenzene" => {
            return Ok(Some(AnalytMol::from_smiles("C=CCOc1ccccc1")?));
        }
        "cyclohexane-1,2,3,4,5,6-hexol" => {
            return Ok(Some(AnalytMol::from_smiles("OC1C(O)C(O)C(O)C(O)C1O")?));
        }
        "pyridine-2-carboxamide" => {
            return Ok(Some(AnalytMol::from_smiles("NC(=O)c1ccccn1")?));
        }
        "pyridine-3-carboxamide" => {
            return Ok(Some(AnalytMol::from_smiles("NC(=O)c1cccnc1")?));
        }
        "pyridine-4-carboxamide" => {
            return Ok(Some(AnalytMol::from_smiles("NC(=O)c1ccncc1")?));
        }
        _ => {}
    }
    // 1-<R>pyrrolidine-2,5-dione (yield multi-substituent rings to R8b parser)
    if let Some(pref) = core.strip_suffix("pyrrolidine-2,5-dione") {
        let pref = pref.trim_end_matches('-');
        if split_top_level_dashes(pref).len() == 2 {
            if let Some(rsub) = pref.strip_prefix("1-") {
                let mut mol = AnalytMol::from_smiles("O=C1CCC(=O)N1")?;
                let n_idx = (0..mol.atoms.len())
                    .find(|&i| mol.atoms[i].element == "N")
                    .ok_or_else(|| "missing N in pyrrolidine-2,5-dione".to_string())?;
                attach_substituent(&mut mol, n_idx, rsub)?;
                return Ok(Some(mol));
            }
        }
    }
    // 1-<R>pyrrolidin-2-one (yield multi-substituent rings to R8b parser)
    if let Some(pref) = core.strip_suffix("pyrrolidin-2-one") {
        let pref = pref.trim_end_matches('-');
        if split_top_level_dashes(pref).len() == 2 {
            if let Some(rsub) = pref.strip_prefix("1-") {
                let mut mol = AnalytMol::from_smiles("O=C1CCCN1")?;
                let n_idx = (0..mol.atoms.len())
                    .find(|&i| mol.atoms[i].element == "N")
                    .ok_or_else(|| "missing N in pyrrolidin-2-one".to_string())?;
                attach_substituent(&mut mol, n_idx, rsub)?;
                return Ok(Some(mol));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// R8b: General Blue Book ring builders & mirrored round-trip parsers
// (substituted von Baeyer bicyclo/spiro, fused & monocyclic heteroaromatics,
// skeletal-replacement monocycles 3..=12 incl. lactones/lactams/diones,
// ring-attached senior functional groups, and sulfonic acids over heterocycles).
// Zero formula heuristics; every emitted name is verified by WL round-trip.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum RingFgKind {
    CarboxylicAcid, // rank 1 -> -carboxylic acid
    SulfonicAcid,   // rank 2 -> -sulfonic acid
    Ester,          // rank 3 -> <alkyl> ...-carboxylate
    Amide,          // rank 5 -> ...-carboxamide
    Nitrile,        // rank 6 -> ...-carbonitrile
    Aldehyde,       // rank 7 -> ...-carbaldehyde
    Ketone,         // rank 8 -> ...-one / -dione
    Alcohol,        // rank 9 -> ...-ol / -diol / -triol
    Amine,          // rank 11 -> ...-amine
}

#[derive(Clone, Debug)]
struct RingFgSite {
    ring_atom: usize,
    kind: RingFgKind,
    skip_atoms: Vec<usize>,
    ester_alkyl: Option<String>,
    amide_n_subs: Vec<String>,
}

fn ring_fg_suffix_name(kind: RingFgKind) -> &'static str {
    match kind {
        RingFgKind::CarboxylicAcid => "carboxylic acid",
        RingFgKind::SulfonicAcid => "sulfonic acid",
        RingFgKind::Ester => "carboxylate",
        RingFgKind::Amide => "carboxamide",
        RingFgKind::Nitrile => "carbonitrile",
        RingFgKind::Aldehyde => "carbaldehyde",
        RingFgKind::Ketone => "one",
        RingFgKind::Alcohol => "ol",
        RingFgKind::Amine => "amine",
    }
}

fn detect_ring_fg_sites(
    mol: &AnalytMol,
    rset: &HashSet<usize>,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
) -> (Option<RingFgKind>, Vec<RingFgSite>) {
    let mut sites: Vec<RingFgSite> = Vec::new();
    for &ra in rset {
        for &(nb, bi) in &adj[ra] {
            if rset.contains(&nb) || mol.atoms[nb].element == "H" {
                continue;
            }
            let el = mol.atoms[nb].element.as_str();
            let ord = mol.bonds[bi].order;
            if el == "O" && ord == 2 && adj[nb].iter().all(|&(y, _)| y == ra) {
                sites.push(RingFgSite {
                    ring_atom: ra,
                    kind: RingFgKind::Ketone,
                    skip_atoms: vec![nb],
                    ester_alkyl: None,
                    amide_n_subs: Vec::new(),
                });
            } else if el == "O"
                && ord == 1
                && mol.atoms[ra].element == "C"
                && adj[nb]
                    .iter()
                    .all(|&(y, _)| y == ra || mol.atoms[y].element == "H")
            {
                sites.push(RingFgSite {
                    ring_atom: ra,
                    kind: RingFgKind::Alcohol,
                    skip_atoms: vec![nb],
                    ester_alkyl: None,
                    amide_n_subs: Vec::new(),
                });
            } else if el == "N" && ord == 1 && mol.atoms[ra].element == "C" {
                let n_heavy: Vec<usize> = adj[nb]
                    .iter()
                    .map(|&(y, _)| y)
                    .filter(|&y| y != ra && mol.atoms[y].element != "H")
                    .collect();
                let is_nitro_or_amide = n_heavy.iter().any(|&y| {
                    mol.atoms[y].element == "O"
                        || (mol.atoms[y].element == "C"
                            && adj[y].iter().any(|&(o, obi)| {
                                mol.atoms[o].element == "O" && mol.bonds[obi].order == 2
                            }))
                        || (mol.atoms[y].element == "S"
                            && adj[y]
                                .iter()
                                .filter(|&&(o, obi)| {
                                    mol.atoms[o].element == "O" && mol.bonds[obi].order == 2
                                })
                                .count()
                                >= 2)
                });
                if !is_nitro_or_amide
                    && n_heavy.is_empty()
                    && adj[nb]
                        .iter()
                        .all(|&(y, _)| y == ra || mol.atoms[y].element == "H")
                {
                    sites.push(RingFgSite {
                        ring_atom: ra,
                        kind: RingFgKind::Amine,
                        skip_atoms: vec![nb],
                        ester_alkyl: None,
                        amide_n_subs: Vec::new(),
                    });
                }
            } else if el == "S" && ord == 1 {
                let dbl_o: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| mol.atoms[y].element == "O" && mol.bonds[obi].order == 2)
                    .map(|&(y, _)| y)
                    .collect();
                let sgl_oh: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| {
                        y != ra
                            && mol.atoms[y].element == "O"
                            && mol.bonds[obi].order == 1
                            && adj[y]
                                .iter()
                                .all(|&(z, _)| z == nb || mol.atoms[z].element == "H")
                    })
                    .map(|&(y, _)| y)
                    .collect();
                if dbl_o.len() >= 2 && sgl_oh.len() == 1 {
                    let mut skip = vec![nb, sgl_oh[0]];
                    skip.extend_from_slice(&dbl_o);
                    sites.push(RingFgSite {
                        ring_atom: ra,
                        kind: RingFgKind::SulfonicAcid,
                        skip_atoms: skip,
                        ester_alkyl: None,
                        amide_n_subs: Vec::new(),
                    });
                }
            } else if el == "C" && ord == 1 {
                let dbl_o: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| mol.atoms[y].element == "O" && mol.bonds[obi].order == 2)
                    .map(|&(y, _)| y)
                    .collect();
                let sgl_o: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| {
                        y != ra && mol.atoms[y].element == "O" && mol.bonds[obi].order == 1
                    })
                    .map(|&(y, _)| y)
                    .collect();
                let tri_n: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| mol.atoms[y].element == "N" && mol.bonds[obi].order == 3)
                    .map(|&(y, _)| y)
                    .collect();
                let sgl_n: Vec<usize> = adj[nb]
                    .iter()
                    .filter(|&&(y, obi)| {
                        y != ra && mol.atoms[y].element == "N" && mol.bonds[obi].order == 1
                    })
                    .map(|&(y, _)| y)
                    .collect();
                let heavy_nbs: Vec<usize> = adj[nb]
                    .iter()
                    .map(|&(y, _)| y)
                    .filter(|&y| y != ra && mol.atoms[y].element != "H")
                    .collect();
                if dbl_o.len() == 1 && sgl_o.len() == 1 && heavy_nbs.len() == 2 {
                    let ox = sgl_o[0];
                    let ox_nbs: Vec<usize> = adj[ox]
                        .iter()
                        .map(|&(y, _)| y)
                        .filter(|&y| y != nb && mol.atoms[y].element != "H")
                        .collect();
                    if ox_nbs.is_empty() {
                        sites.push(RingFgSite {
                            ring_atom: ra,
                            kind: RingFgKind::CarboxylicAcid,
                            skip_atoms: vec![nb, dbl_o[0], ox],
                            ester_alkyl: None,
                            amide_n_subs: Vec::new(),
                        });
                    } else if ox_nbs.len() == 1 {
                        if let Some(rn) =
                            describe_substituent_ex(mol, ox_nbs[0], ox, adj, stereo, 0)
                        {
                            let mut skip = vec![nb, dbl_o[0], ox];
                            collect_subtree_atoms(ox_nbs[0], ox, adj, &mut skip);
                            sites.push(RingFgSite {
                                ring_atom: ra,
                                kind: RingFgKind::Ester,
                                skip_atoms: skip,
                                ester_alkyl: Some(rn),
                                amide_n_subs: Vec::new(),
                            });
                        }
                    }
                } else if dbl_o.len() == 1 && sgl_n.len() == 1 && heavy_nbs.len() == 2 {
                    let ni = sgl_n[0];
                    let mut n_subs = Vec::new();
                    let mut skip = vec![nb, dbl_o[0], ni];
                    let mut ok = true;
                    for &(y, _) in &adj[ni] {
                        if y == nb || mol.atoms[y].element == "H" {
                            continue;
                        }
                        if let Some(sn) = describe_substituent_ex(mol, y, ni, adj, stereo, 0) {
                            n_subs.push(sn);
                            collect_subtree_atoms(y, ni, adj, &mut skip);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        sites.push(RingFgSite {
                            ring_atom: ra,
                            kind: RingFgKind::Amide,
                            skip_atoms: skip,
                            ester_alkyl: None,
                            amide_n_subs: n_subs,
                        });
                    }
                } else if tri_n.len() == 1 && heavy_nbs.len() == 1 {
                    sites.push(RingFgSite {
                        ring_atom: ra,
                        kind: RingFgKind::Nitrile,
                        skip_atoms: vec![nb, tri_n[0]],
                        ester_alkyl: None,
                        amide_n_subs: Vec::new(),
                    });
                } else if dbl_o.len() == 1 && heavy_nbs.len() == 1 && mol.total_h_count(nb) >= 1 {
                    sites.push(RingFgSite {
                        ring_atom: ra,
                        kind: RingFgKind::Aldehyde,
                        skip_atoms: vec![nb, dbl_o[0]],
                        ester_alkyl: None,
                        amide_n_subs: Vec::new(),
                    });
                }
            }
        }
    }
    let best = sites.iter().map(|s| s.kind).min();
    if let Some(k) = best {
        // Only emit ester / amide suffix when unique (single principal ester/amide).
        let chosen: Vec<RingFgSite> = sites.into_iter().filter(|s| s.kind == k).collect();
        if matches!(k, RingFgKind::Ester | RingFgKind::Amide) && chosen.len() != 1 {
            return (None, Vec::new());
        }
        (Some(k), chosen)
    } else {
        (None, Vec::new())
    }
}

fn collect_subtree_atoms(
    start: usize,
    parent: usize,
    adj: &[Vec<(usize, usize)>],
    out: &mut Vec<usize>,
) {
    let mut stack = vec![start];
    let mut seen: HashSet<usize> = out.iter().copied().collect();
    seen.insert(parent);
    while let Some(u) = stack.pop() {
        if !seen.insert(u) {
            continue;
        }
        out.push(u);
        for &(v, _) in &adj[u] {
            if !seen.contains(&v) {
                stack.push(v);
            }
        }
    }
}

fn format_het_prefixes(het_locs: &[(usize, &str)]) -> String {
    if het_locs.is_empty() {
        return String::new();
    }
    // IUPAC 2013 P-14.2 replacement prefix order: oxa > thia > aza.
    let mut out = Vec::new();
    for kind in ["oxa", "thia", "aza"] {
        let mut locs: Vec<usize> = het_locs
            .iter()
            .filter(|&&(_, k)| k == kind)
            .map(|&(l, _)| l)
            .collect();
        if !locs.is_empty() {
            locs.sort_unstable();
            let lstr = locs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            out.push(format!("{lstr}-{}{kind}", mult_prefix(locs.len())));
        }
    }
    out.join("-")
}

fn parse_leading_het_prefixes(s: &str) -> (Vec<(usize, &'static str)>, &str) {
    let mut out = Vec::new();
    let mut cur = s;
    loop {
        let mut matched = false;
        for (het, elem) in [("oxa", "O"), ("thia", "S"), ("aza", "N")] {
            for mult in ["hexa", "penta", "tetra", "tri", "di", ""] {
                let pat = format!("{mult}{het}");
                if let Some(pos) = cur.find('-') {
                    let loc_s = &cur[..pos];
                    let after_dash = &cur[pos + 1..];
                    if loc_s
                        .split(',')
                        .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                    {
                        if let Some(rest) = after_dash.strip_prefix(&pat) {
                            let locs = parse_locant_csv(loc_s);
                            for l in locs {
                                out.push((l, elem));
                            }
                            cur = rest.trim_start_matches('-');
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if matched {
                break;
            }
        }
        if !matched {
            break;
        }
    }
    (out, cur)
}

fn apply_ring_suffix_to_mol(
    mol: &mut AnalytMol,
    order: &[usize],
    suffix_str: &str,
    ester_prefix: Option<&str>,
    n_subs: &[(String, String)],
) -> Result<Option<usize>, String> {
    if suffix_str.is_empty() {
        return Ok(None);
    }
    let trimmed = suffix_str.trim_start_matches('-');
    let (locs, kind_str) = if let Some((ls, ks)) = trimmed.split_once('-') {
        let l = parse_locant_csv(ls);
        if l.is_empty() {
            (vec![1], trimmed)
        } else {
            (l, ks)
        }
    } else {
        (vec![1], trimmed)
    };
    let base_kind = {
        let mut k = kind_str;
        for m in ["tetra", "tri", "di"] {
            if let Some(r) = k.strip_prefix(m) {
                if matches!(
                    r,
                    "ol" | "one"
                        | "amine"
                        | "carboxylic acid"
                        | "carboxylate"
                        | "carboxamide"
                        | "carbonitrile"
                        | "carbaldehyde"
                ) {
                    k = r;
                    break;
                }
            }
        }
        k
    };
    let mut amide_n: Option<usize> = None;
    for loc in locs {
        if loc == 0 || loc > order.len() {
            return Err(format!(
                "invalid ring suffix locant {loc} for size {}",
                order.len()
            ));
        }
        let att = order[loc - 1];
        match base_kind {
            "ol" => {
                dec_implicit_h(mol, att, 1);
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(att, o));
            }
            "one" => {
                // If `att` belongs to an aromatic ring (e.g. quinolin-2-one / quinolin-4-one /
                // pyridin-2-one), dearomatize that ring (keeping any fused benzene ring aromatic),
                // drop bonds incident to `att` to single, and re-Kekulize remaining C=C pairs.
                let rings_now = mol.sssr_rings();
                let target_ring_opt = rings_now
                    .iter()
                    .find(|r| {
                        r.contains(&att)
                            && r.iter()
                                .any(|&a| matches!(mol.atoms[a].element.as_str(), "N" | "O" | "S"))
                            && r.iter().any(|&a| mol.aromatic_atoms()[a])
                    })
                    .cloned();
                if let Some(tr) = target_ring_opt {
                    let tr_len = tr.len();
                    let tr_set: HashSet<usize> = tr.iter().copied().collect();
                    let other_arom: HashSet<usize> = rings_now
                        .iter()
                        .filter(|r| r.as_slice() != tr.as_slice())
                        .flat_map(|r| r.iter().copied())
                        .collect();
                    // Dearomatize non-shared bonds of `tr` to single bonds.
                    for i in 0..tr_len {
                        let u = tr[i];
                        let v = tr[(i + 1) % tr_len];
                        if let Some(bi) = mol.bond_between(u, v) {
                            let shared_with_other =
                                other_arom.contains(&u) && other_arom.contains(&v);
                            if !shared_with_other {
                                mol.bonds[bi].aromatic = false;
                                mol.bonds[bi].order = 1;
                            }
                        }
                    }
                    // Also clear aromatic flag on the ring atoms unique to `tr` (not shared bridgeheads).
                    let _ = &tr_set;
                    // Greedily assign double bonds to disjoint adjacent C-C pairs excluding `att` and bridgeheads.
                    let mut used: HashSet<usize> = HashSet::new();
                    used.insert(att);
                    for i in 0..tr_len {
                        let u = tr[i];
                        let v = tr[(i + 1) % tr_len];
                        if used.contains(&u) || used.contains(&v) {
                            continue;
                        }
                        if other_arom.contains(&u) || other_arom.contains(&v) {
                            continue;
                        }
                        if mol.atoms[u].element == "C" && mol.atoms[v].element == "C" {
                            if let Some(bi) = mol.bond_between(u, v) {
                                if !mol.bonds[bi].aromatic {
                                    mol.bonds[bi].order = 2;
                                    used.insert(u);
                                    used.insert(v);
                                }
                            }
                        }
                    }
                    mol.atoms[att].implicit_h = Some(0);
                } else {
                    dec_implicit_h(mol, att, 2);
                }
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::double(att, o));
            }
            "amine" => {
                dec_implicit_h(mol, att, 1);
                let n = mol.add_atom(AnalytAtom::new("N"));
                mol.add_bond(AnalytBond::single(att, n));
                amide_n = Some(n);
            }
            "carbaldehyde" => {
                dec_implicit_h(mol, att, 1);
                let c = mol.add_atom(AnalytAtom::new("C"));
                let o = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(att, c));
                mol.add_bond(AnalytBond::double(c, o));
            }
            "carbonitrile" => {
                dec_implicit_h(mol, att, 1);
                let c = mol.add_atom(AnalytAtom::new("C"));
                let n = mol.add_atom(AnalytAtom::new("N"));
                mol.add_bond(AnalytBond::single(att, c));
                mol.add_bond(AnalytBond::triple(c, n));
            }
            "carboxylic acid" => {
                dec_implicit_h(mol, att, 1);
                let c = mol.add_atom(AnalytAtom::new("C"));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(att, c));
                mol.add_bond(AnalytBond::double(c, o1));
                mol.add_bond(AnalytBond::single(c, o2));
            }
            "sulfonic acid" => {
                dec_implicit_h(mol, att, 1);
                let s = mol.add_atom(AnalytAtom::new("S"));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                let o3 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(att, s));
                mol.add_bond(AnalytBond::double(s, o1));
                mol.add_bond(AnalytBond::double(s, o2));
                mol.add_bond(AnalytBond::single(s, o3));
            }
            "carboxylate" => {
                dec_implicit_h(mol, att, 1);
                let c = mol.add_atom(AnalytAtom::new("C"));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(att, c));
                mol.add_bond(AnalytBond::double(c, o1));
                mol.add_bond(AnalytBond::single(c, o2));
                if let Some(ep) = ester_prefix {
                    let inner = unwrap_one_enclosing(ep).unwrap_or(ep);
                    attach_substituent(mol, o2, inner)?;
                }
            }
            "carboxamide" => {
                dec_implicit_h(mol, att, 1);
                let c = mol.add_atom(AnalytAtom::new("C"));
                let o = mol.add_atom(AnalytAtom::new("O"));
                let n = mol.add_atom(AnalytAtom::new("N"));
                mol.add_bond(AnalytBond::single(att, c));
                mol.add_bond(AnalytBond::double(c, o));
                mol.add_bond(AnalytBond::single(c, n));
                amide_n = Some(n);
            }
            _ => return Err(format!("unsupported ring suffix '{base_kind}'")),
        }
    }
    if let Some(ni) = amide_n {
        for (l, s) in n_subs {
            if l == "n" {
                attach_substituent(mol, ni, s)?;
            }
        }
    }
    Ok(amide_n)
}

type RingPrefixSubs = (Vec<(String, String)>, Vec<(usize, String)>);
type RingLocKey = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>);

fn split_prefix_n_and_numeric(prefix: &str) -> Result<RingPrefixSubs, String> {
    let p = prefix.trim_end_matches('-');
    if p.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let tokens = split_top_level_dashes(p);
    let mut n_subs = Vec::new();
    let mut num_subs = Vec::new();
    let mut pending: Vec<String> = Vec::new();
    for tok in tokens {
        let is_loc = !tok.is_empty()
            && tok
                .split(',')
                .all(|x| x == "n" || (!x.is_empty() && x.chars().all(|c| c.is_ascii_digit())));
        if is_loc {
            pending = tok.split(',').map(str::to_string).collect();
            continue;
        }
        let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
        let sub_name = strip_sub_mult_prefix(sub_tok);
        if pending.is_empty() {
            num_subs.push((1, sub_name.to_string()));
        } else {
            for l in pending.drain(..) {
                if l == "n" {
                    n_subs.push(("n".to_string(), sub_name.to_string()));
                } else if let Ok(num) = l.parse::<usize>() {
                    num_subs.push((num, sub_name.to_string()));
                }
            }
        }
    }
    Ok((n_subs, num_subs))
}

fn format_ring_parent_with_fg(
    parent_base: &str,
    fg_kind: Option<RingFgKind>,
    fg_locs: &[usize],
    ester_alkyl: Option<&str>,
    unsat_is_ane: bool,
    all_subs: &[(String, String)],
) -> String {
    let pref = format_str_loc_subs(all_subs);
    let join_pref = |p: &str, base: &str| -> String {
        if p.is_empty() {
            base.to_string()
        } else if base.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            format!("{p}-{base}")
        } else {
            format!("{p}{base}")
        }
    };
    let Some(fk) = fg_kind else {
        return join_pref(&pref, parent_base);
    };
    let mut sorted_locs = fg_locs.to_vec();
    sorted_locs.sort_unstable();
    let lcsv = sorted_locs
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mult = mult_prefix(sorted_locs.len());
    let suf_name = ring_fg_suffix_name(fk);
    let base_trimmed = if matches!(
        fk,
        RingFgKind::Ketone | RingFgKind::Alcohol | RingFgKind::Amine
    ) && sorted_locs.len() == 1
        && (unsat_is_ane || parent_base.ends_with('e'))
    {
        parent_base.strip_suffix('e').unwrap_or(parent_base)
    } else {
        parent_base
    };
    let core_name = if all_subs.is_empty()
        && sorted_locs.len() == 1
        && unsat_is_ane
        && parent_base.starts_with("cyclo")
        && matches!(
            fk,
            RingFgKind::CarboxylicAcid
                | RingFgKind::Alcohol
                | RingFgKind::Ketone
                | RingFgKind::Amine
        ) {
        format!("{}{suf_name}", join_pref(&pref, base_trimmed))
    } else {
        format!("{}-{lcsv}-{mult}{suf_name}", join_pref(&pref, base_trimmed))
    };
    if fk == RingFgKind::Ester {
        if let Some(ea) = ester_alkyl {
            return format!("{} {core_name}", wrap_compound_sub(ea));
        }
    }
    core_name
}

// --- R8b-4 / Sulfonic acids: R-SO3H over heterocycles (e.g., 3-(morpholin-4-yl)propane-1-sulfonic acid) ---

fn try_name_sulfonic_acid_with_rings(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
) -> Option<String> {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let mut so3h_sites: Vec<(usize, usize)> = Vec::new(); // (s_idx, c_idx)
    for (i, a) in mol.atoms.iter().enumerate() {
        if a.element != "S" || rset.contains(&i) {
            continue;
        }
        let dbl_o = adj[i]
            .iter()
            .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            .count();
        let sgl_oh = adj[i]
            .iter()
            .filter(|&&(x, bi)| {
                mol.atoms[x].element == "O"
                    && mol.bonds[bi].order == 1
                    && adj[x]
                        .iter()
                        .all(|&(y, _)| y == i || mol.atoms[y].element == "H")
            })
            .count();
        if dbl_o >= 2 && sgl_oh == 1 {
            if let Some(&(ci, _)) = adj[i]
                .iter()
                .find(|&&(x, _)| !rset.contains(&x) && mol.atoms[x].element == "C")
            {
                so3h_sites.push((i, ci));
            }
        }
    }
    if so3h_sites.len() != 1 {
        return None;
    }
    let (s_idx, c_root) = so3h_sites[0];
    let (chain, unsat, subs, st_prefix) =
        build_rooted_acyclic_chain(mol, c_root, s_idx, adj, stereo, rings)?;
    if chain.is_empty() {
        return None;
    }
    let pref = format_substituent_prefix(&subs);
    let stem = alkane_stem(chain.len());
    let base_unsat = if unsat == "an" {
        "ane".to_string()
    } else {
        format!("{unsat}e")
    };
    if chain.len() == 1 && subs.is_empty() && unsat == "an" {
        return Some("methanesulfonic acid".to_string());
    }
    Some(format!(
        "{st_prefix}{pref}{stem}{base_unsat}-1-sulfonic acid"
    ))
}

fn try_parse_sulfonic_acid(
    core: &str,
    _stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    let Some(before) = core.strip_suffix("-sulfonic acid") else {
        return Ok(None);
    };
    let Some((left, loc_str)) = before.rsplit_once('-') else {
        return Ok(None);
    };
    let Ok(s_loc) = loc_str.parse::<usize>() else {
        return Ok(None);
    };
    let mut stems: Vec<(usize, String)> = (1..=20).map(|n| (n, alkane_stem(n))).collect();
    stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
    let mut depth_mask = vec![0usize; left.len()];
    let mut d = 0usize;
    for (bi, ch) in left.char_indices() {
        if matches!(ch, '(' | '[' | '{') {
            d += 1;
            depth_mask[bi] = d;
        } else if matches!(ch, ')' | ']' | '}') {
            depth_mask[bi] = d;
            d = d.saturating_sub(1);
        } else {
            depth_mask[bi] = d;
        }
    }
    type SulfonicStemMatch = (usize, usize, usize, Option<(u8, Vec<usize>)>);
    let mut matched: Option<SulfonicStemMatch> = None;
    for (n, st) in stems {
        let mut end = left.len();
        while let Some(pos) = left[..end].rfind(&st) {
            end = pos;
            if depth_mask.get(pos).copied().unwrap_or(0) != 0 {
                continue;
            }
            let after = &left[pos + st.len()..];
            if after == "ane" {
                matched = Some((pos, pos + st.len(), n, None));
                break;
            } else if after == "ene" {
                matched = Some((pos, pos + st.len(), n, Some((2, vec![1]))));
                break;
            } else if after == "yne" {
                matched = Some((pos, pos + st.len(), n, Some((3, vec![1]))));
                break;
            } else if let Some(tr) = after.strip_prefix('-') {
                if let Some((ls, rest)) = tr.split_once('-') {
                    if rest == "ene" || rest == "en" {
                        matched = Some((pos, pos + st.len(), n, Some((2, parse_locant_csv(ls)))));
                        break;
                    } else if rest == "yne" || rest == "yn" {
                        matched = Some((pos, pos + st.len(), n, Some((3, parse_locant_csv(ls)))));
                        break;
                    }
                }
            }
        }
        if matched.is_some() {
            break;
        }
    }
    let Some((r_start, _r_end, chain_len, unsat)) = matched else {
        return Ok(None);
    };
    if s_loc == 0 || s_loc > chain_len {
        return Err(format!("invalid sulfonic acid locant {s_loc} in '{core}'"));
    }
    let mut mol = AnalytMol::new();
    for _ in 0..chain_len {
        mol.add_atom(AnalytAtom::new("C"));
    }
    for i in 0..(chain_len - 1) {
        mol.add_bond(AnalytBond::single(i, i + 1));
    }
    if let Some((ord, locs)) = unsat {
        for l in locs {
            if l >= 1 && l < chain_len {
                if let Some(bi) = mol.bond_between(l - 1, l) {
                    mol.bonds[bi].order = ord;
                }
            }
        }
    }
    let s = mol.add_atom(AnalytAtom::new("S"));
    let o1 = mol.add_atom(AnalytAtom::new("O"));
    let o2 = mol.add_atom(AnalytAtom::new("O"));
    let o3 = mol.add_atom(AnalytAtom::new("O"));
    mol.add_bond(AnalytBond::single(s_loc - 1, s));
    mol.add_bond(AnalytBond::double(s, o1));
    mol.add_bond(AnalytBond::double(s, o2));
    mol.add_bond(AnalytBond::single(s, o3));
    let prefix = left[..r_start].trim_end_matches('-');
    if !prefix.is_empty() {
        for (loc, sub) in parse_substituent_list(prefix)? {
            if loc == 0 || loc > chain_len {
                return Err(format!("invalid sulfonic acid substituent locant {loc}"));
            }
            attach_substituent(&mut mol, loc - 1, &sub)?;
        }
    }
    Ok(Some(mol))
}

// --- R8b-1: Substituted von Baeyer bicyclo & spiro parents ---

fn try_name_r8b_von_baeyer_general(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    if rings.len() != 2 {
        return None;
    }
    let mut ring_union: Vec<usize> = rings[0].clone();
    for &a in &rings[1] {
        if !ring_union.contains(&a) {
            ring_union.push(a);
        }
    }
    if ring_union.iter().any(|&a| arom_atoms[a]) {
        return None;
    }
    let rset: HashSet<usize> = ring_union.iter().copied().collect();
    if ring_union
        .iter()
        .any(|&a| !matches!(mol.atoms[a].element.as_str(), "C" | "O" | "S" | "N"))
    {
        return None;
    }
    let vb = analyze_von_baeyer_or_spiro(mol, &ring_union)?;
    let (fg_kind, fg_sites) = detect_ring_fg_sites(mol, &rset, adj, stereo);
    let skip_set: HashSet<usize> = fg_sites
        .iter()
        .flat_map(|s| s.skip_atoms.iter().copied())
        .collect();
    let mut best_key: Option<RingLocKey> = None;
    let mut best_name: Option<String> = None;
    let stem = alkane_stem(ring_union.len());

    for order in &vb.candidate_orders {
        let pos_of = |a: usize| order.iter().position(|&x| x == a).map(|p| p + 1);
        let mut fg_locs: Vec<usize> = fg_sites
            .iter()
            .filter_map(|s| pos_of(s.ring_atom))
            .collect();
        fg_locs.sort_unstable();
        let mut het_locs: Vec<(usize, &str)> = Vec::new();
        for (i, &a) in order.iter().enumerate() {
            match mol.atoms[a].element.as_str() {
                "O" => het_locs.push((i + 1, "oxa")),
                "S" => het_locs.push((i + 1, "thia")),
                "N" => het_locs.push((i + 1, "aza")),
                _ => {}
            }
        }
        let mut het_loc_nums: Vec<usize> = het_locs.iter().map(|&(l, _)| l).collect();
        het_loc_nums.sort_unstable();
        let mut dbl_locs: Vec<usize> = Vec::new();
        let mut has_tri = false;
        for (bi, b) in mol.bonds.iter().enumerate() {
            if !rset.contains(&b.a) || !rset.contains(&b.b) {
                continue;
            }
            if b.order == 3 {
                has_tri = true;
            } else if b.order == 2 {
                let _ = bi;
                let pa = pos_of(b.a)?;
                let pb = pos_of(b.b)?;
                dbl_locs.push(pa.min(pb));
            }
        }
        if has_tri {
            return None;
        }
        dbl_locs.sort_unstable();
        let mut subs: Vec<(String, String)> = Vec::new();
        let mut sub_locs: Vec<usize> = Vec::new();
        let mut ok = true;
        for (i, &ra) in order.iter().enumerate() {
            for &(nb, bi) in &adj[ra] {
                if rset.contains(&nb) || skip_set.contains(&nb) || mol.atoms[nb].element == "H" {
                    continue;
                }
                if mol.bonds[bi].order == 2 {
                    let el = mol.atoms[nb].element.as_str();
                    let term = adj[nb]
                        .iter()
                        .all(|&(y, _)| y == ra || mol.atoms[y].element == "H");
                    let sn = match (el, term) {
                        ("O", true) => Some("oxo".to_string()),
                        ("S", true) => Some("sulfanylidene".to_string()),
                        ("C", true) => Some("methylidene".to_string()),
                        _ => None,
                    };
                    if let Some(s) = sn {
                        subs.push(((i + 1).to_string(), s));
                        sub_locs.push(i + 1);
                        continue;
                    }
                    ok = false;
                    break;
                } else if mol.bonds[bi].order != 1 {
                    ok = false;
                    break;
                }
                if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                    subs.push(((i + 1).to_string(), sn));
                    sub_locs.push(i + 1);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        sub_locs.sort_unstable();
        if fg_kind == Some(RingFgKind::Amide) {
            for sn in &fg_sites[0].amide_n_subs {
                subs.push(("N".to_string(), sn.clone()));
            }
        }
        let key = (fg_locs.clone(), het_loc_nums, dbl_locs.clone(), sub_locs);
        if best_key.as_ref().is_none_or(|b| key < *b) {
            let unsat = if dbl_locs.is_empty() {
                "ane".to_string()
            } else {
                let lcsv = dbl_locs
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("-{lcsv}-{}ene", mult_prefix(dbl_locs.len()))
            };
            let het_pref = format_het_prefixes(&het_locs);
            let parent_base = if het_pref.is_empty() {
                format!("{}{stem}{unsat}", vb.descriptor)
            } else {
                format!("{het_pref}{}{stem}{unsat}", vb.descriptor)
            };
            let ester_alkyl = fg_sites.first().and_then(|s| s.ester_alkyl.as_deref());
            let name = format_ring_parent_with_fg(
                &parent_base,
                fg_kind,
                &fg_locs,
                ester_alkyl,
                dbl_locs.is_empty(),
                &subs,
            );
            best_key = Some(key);
            best_name = Some(name);
        }
    }
    best_name
}

fn try_parse_r8b_von_baeyer(core: &str) -> Result<Option<AnalytMol>, String> {
    let (ester_opt, body) = if core.contains("carboxylate") {
        let Some((ea, rest)) = core.split_once(' ') else {
            return Ok(None);
        };
        (Some(ea), rest)
    } else {
        (None, core)
    };
    let (is_bicyclo, tag) = if body.contains("bicyclo[") {
        (true, "bicyclo[")
    } else if body.contains("spiro[") {
        (false, "spiro[")
    } else {
        return Ok(None);
    };
    let tag_pos = body.find(tag).unwrap();
    let before = body[..tag_pos].trim_end_matches('-');
    let after_tag = &body[tag_pos + tag.len()..];
    let Some((desc, tail)) = after_tag.split_once(']') else {
        return Err(format!("malformed von Baeyer descriptor in '{core}'"));
    };
    let parts: Vec<usize> = desc
        .split('.')
        .map(|x| x.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("invalid bridge/ring lengths '{desc}'"))?;
    let (mut mol, order) = if is_bicyclo {
        if parts.len() != 3 {
            return Err(format!("bicyclo requires 3 lengths, got '{desc}'"));
        }
        let mut m = AnalytMol::new();
        let b0 = m.add_atom(AnalytAtom::new("C"));
        let mut ord = vec![b0];
        let mut br0 = Vec::new();
        let mut prev = b0;
        for _ in 0..parts[0] {
            let c = m.add_atom(AnalytAtom::new("C"));
            m.add_bond(AnalytBond::single(prev, c));
            br0.push(c);
            ord.push(c);
            prev = c;
        }
        let b1 = m.add_atom(AnalytAtom::new("C"));
        m.add_bond(AnalytBond::single(prev, b1));
        ord.push(b1);
        // bridge 1 stored from b1 -> b0 in canonical numbering
        prev = b1;
        for _ in 0..parts[1] {
            let c = m.add_atom(AnalytAtom::new("C"));
            m.add_bond(AnalytBond::single(prev, c));
            ord.push(c);
            prev = c;
        }
        m.add_bond(AnalytBond::single(prev, b0));
        // bridge 2 stored from b0 -> b1
        prev = b0;
        for _ in 0..parts[2] {
            let c = m.add_atom(AnalytAtom::new("C"));
            m.add_bond(AnalytBond::single(prev, c));
            ord.push(c);
            prev = c;
        }
        m.add_bond(AnalytBond::single(prev, b1));
        (m, ord)
    } else {
        if parts.len() != 2 || parts[0] < 2 || parts[1] < 2 {
            return Err(format!("invalid spiro descriptor '{desc}'"));
        }
        let mut m = AnalytMol::new();
        let mut ord = Vec::new();
        let mut arm0 = Vec::new();
        for i in 0..parts[0] {
            let c = m.add_atom(AnalytAtom::new("C"));
            if i > 0 {
                m.add_bond(AnalytBond::single(arm0[i - 1], c));
            }
            arm0.push(c);
            ord.push(c);
        }
        let s = m.add_atom(AnalytAtom::new("C"));
        m.add_bond(AnalytBond::single(*arm0.last().unwrap(), s));
        ord.push(s);
        let mut prev = s;
        for _ in 0..parts[1] {
            let c = m.add_atom(AnalytAtom::new("C"));
            m.add_bond(AnalytBond::single(prev, c));
            ord.push(c);
            prev = c;
        }
        m.add_bond(AnalytBond::single(prev, s));
        m.add_bond(AnalytBond::single(arm0[0], s));
        (m, ord)
    };

    // Parse stem, unsaturation, and optional senior suffix from `tail`.
    let mut stems: Vec<(usize, String)> = (1..=30).map(|n| (n, alkane_stem(n))).collect();
    stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
    let mut stem_end = None;
    for (n, st) in stems {
        if tail.starts_with(&st) && n == order.len() {
            stem_end = Some(st.len());
            break;
        }
    }
    let Some(se) = stem_end else {
        return Err(format!("unknown von Baeyer stem in '{core}'"));
    };
    let after_stem = &tail[se..];
    let mut suf_part = "";
    let mut dbl_locs: Vec<usize> = Vec::new();
    if let Some(rest) = after_stem
        .strip_prefix("ane")
        .or_else(|| after_stem.strip_prefix("an"))
    {
        suf_part = rest;
    } else if after_stem.starts_with('-') {
        let trimmed = after_stem.trim_start_matches('-');
        if let Some((ls, rest)) = trimmed.split_once('-') {
            if let Some(en_pos) = rest.find("en") {
                dbl_locs = parse_locant_csv(ls);
                let after_en = &rest[en_pos + 2..];
                suf_part = after_en.strip_prefix('e').unwrap_or(after_en);
            } else {
                suf_part = after_stem;
            }
        }
    } else {
        suf_part = after_stem;
    }
    for l in dbl_locs {
        if l >= 1 && l < order.len() {
            if let Some(bi) = mol.bond_between(order[l - 1], order[l]) {
                mol.bonds[bi].order = 2;
            }
        }
    }

    // Parse skeletal heteroatom replacement prefixes (right side of `before`, adjacent to bicyclo/spiro).
    let (het_list, sub_prefix) = extract_trailing_het_prefixes(before);
    for (loc, el) in het_list {
        if loc >= 1 && loc <= order.len() {
            mol.atoms[order[loc - 1]].element = el.to_string();
        }
    }
    let (n_subs, num_subs) = split_prefix_n_and_numeric(sub_prefix)?;
    apply_ring_suffix_to_mol(&mut mol, &order, suf_part, ester_opt, &n_subs)?;
    for (loc, sub) in num_subs {
        if loc == 0 || loc > order.len() {
            return Err(format!("invalid von Baeyer locant {loc} in '{core}'"));
        }
        attach_substituent(&mut mol, order[loc - 1], &sub)?;
    }
    Ok(Some(mol))
}

fn extract_trailing_het_prefixes(before: &str) -> (Vec<(usize, &'static str)>, &str) {
    let mut hets: Vec<(usize, &'static str)> = Vec::new();
    let mut cur = before.trim_end_matches('-');
    loop {
        let mut matched = false;
        for (het, elem) in [("oxa", "O"), ("thia", "S"), ("aza", "N")] {
            for mult in ["hexa", "penta", "tetra", "tri", "di", ""] {
                let pat = format!("-{mult}{het}");
                if let Some(idx) = cur.rfind(&pat) {
                    if idx + pat.len() == cur.len() {
                        let left = &cur[..idx];
                        let loc_start = left.rfind('-').map_or(0, |p| p + 1);
                        let loc_s = &left[loc_start..];
                        if !loc_s.is_empty()
                            && loc_s
                                .split(',')
                                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                        {
                            for l in parse_locant_csv(loc_s) {
                                hets.push((l, elem));
                            }
                            cur = left[..loc_start].trim_end_matches('-');
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if matched {
                break;
            }
        }
        if !matched {
            break;
        }
    }
    // Also handle bare leading `<loc>-<het>` when `sub_prefix` is empty.
    let (lead, rest) = parse_leading_het_prefixes(cur);
    if rest.is_empty() && !lead.is_empty() {
        hets.extend(lead);
        return (hets, "");
    }
    (hets, cur)
}

// --- R8b-2: Substituted fused heteroaromatics & carbocycles + mono heteroaromatics ---

fn fused_templates() -> &'static [(&'static str, &'static str)] {
    &[
        ("quinoline", "c1ccc2ncccc2c1"),
        ("isoquinoline", "c1ccc2cnccc2c1"),
        ("quinoxaline", "c1ccc2nccnc2c1"),
        ("quinazoline", "c1ccc2ncncc2c1"),
        ("1H-indole", "c1ccc2[nH]ccc2c1"),
        ("1H-indazole", "c1ccc2[nH]ncc2c1"),
        ("1H-benzimidazole", "c1ccc2[nH]cnc2c1"),
        ("1-benzofuran", "c1ccc2occc2c1"),
        ("1-benzothiophene", "c1ccc2sccc2c1"),
        ("1,3-benzoxazole", "c1ccc2ocnc2c1"),
        ("1,3-benzothiazole", "c1ccc2scnc2c1"),
        ("naphthalene", "c1ccc2ccccc2c1"),
        ("anthracene", "c1ccc2cc3ccccc3cc2c1"),
        ("9H-carbazole", "c1ccc2c(c1)[nH]c1ccccc21"),
    ]
}

fn canonical_fused_radical_locant(
    tname: &str,
    mol: &AnalytMol,
    ord: &[usize],
    comp_set: &HashSet<usize>,
    start: usize,
    adj: &[Vec<(usize, usize)>],
) -> Option<usize> {
    let rdeg_comp = |a: usize| {
        adj[a]
            .iter()
            .filter(|&&(x, _)| comp_set.contains(&x))
            .count()
    };
    let is_bh = |a: usize| rdeg_comp(a) >= 3;
    let bh_nbrs = |a: usize| {
        adj[a]
            .iter()
            .filter(|&&(x, _)| comp_set.contains(&x) && is_bh(x))
            .count()
    };
    match tname {
        "naphthalene" => {
            if is_bh(start) {
                None
            } else if bh_nbrs(start) >= 1 {
                Some(1)
            } else {
                Some(2)
            }
        }
        "anthracene" => {
            if is_bh(start) {
                None
            } else {
                match bh_nbrs(start) {
                    n if n >= 2 => Some(9),
                    1 => Some(1),
                    _ => Some(2),
                }
            }
        }
        "quinoxaline" => {
            let pos = ord.iter().position(|&a| a == start)?;
            match pos + 1 {
                2 | 3 => Some(2),
                5 | 8 => Some(5),
                6 | 7 => Some(6),
                other => Some(other),
            }
        }
        "9H-carbazole" => {
            if mol.atoms[start].element == "N" {
                return Some(9);
            }
            if is_bh(start) {
                return None;
            }
            let n_atom = *comp_set.iter().find(|&&a| mol.atoms[a].element == "N")?;
            let mut bh_n_list: Vec<usize> = adj[n_atom]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| comp_set.contains(&x) && is_bh(x))
                .collect();
            bh_n_list.sort_unstable();
            for bh_n in bh_n_list {
                let Some(first) = adj[bh_n]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| comp_set.contains(&x) && x != n_atom && !is_bh(x))
                else {
                    continue;
                };
                let mut cur = first;
                let mut prev = bh_n;
                for loc in 1..=4 {
                    if cur == start {
                        return Some(loc);
                    }
                    let Some(nxt) = adj[cur]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| comp_set.contains(&x) && x != prev && !is_bh(x))
                    else {
                        break;
                    };
                    prev = cur;
                    cur = nxt;
                }
            }
            ord.iter().position(|&a| a == start).map(|p| p + 1)
        }
        _ => ord.iter().position(|&a| a == start).map(|p| p + 1),
    }
}

fn canonical_template_order(name: &str, mol: &AnalytMol) -> Option<Vec<usize>> {
    let rings = mol.sssr_rings();
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let adj = mol.adjacency();
    let rdeg = |a: usize| adj[a].iter().filter(|&&(x, _)| rset.contains(&x)).count();
    let mut bhs: Vec<usize> = rset.iter().copied().filter(|&a| rdeg(a) >= 3).collect();
    bhs.sort_unstable();
    match name {
        "quinoline" | "isoquinoline" | "quinoxaline" | "quinazoline" | "1H-indole"
        | "1H-indazole" | "1H-benzimidazole" | "1-benzofuran" | "1-benzothiophene"
        | "1,3-benzoxazole" | "1,3-benzothiazole" => {
            if bhs.len() != 2 {
                return None;
            }
            let het_ring = rings
                .iter()
                .find(|r| r.iter().any(|&a| mol.atoms[a].element != "C"))?;
            let bz_ring = rings
                .iter()
                .find(|r| r.iter().all(|&a| mol.atoms[a].element == "C"))?;
            let hr_s: HashSet<usize> = het_ring.iter().copied().collect();
            let bz_s: HashSet<usize> = bz_ring.iter().copied().collect();
            // Start from heteroatom nearest bridgehead (position 1 for indole/benzofuran/quinoline).
            let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
                "O" => 0usize,
                "S" => 1,
                "N" => 2,
                _ => 9,
            };
            let h1 = *het_ring.iter().min_by_key(|&&a| {
                let adj_bh = adj[a]
                    .iter()
                    .any(|&(x, _)| bz_s.contains(&x) && rdeg(x) >= 3);
                (het_prio(a), usize::from(!adj_bh))
            })?;
            let hp = het_ring.iter().position(|&a| a == h1)?;
            // Walk het ring away from bridgehead first, hitting bridgehead last of het ring.
            let n_h = het_ring.len();
            let mut order = Vec::with_capacity(rset.len());
            let dir = if bhs.contains(&het_ring[(hp + 1) % n_h]) {
                -1isize
            } else {
                1isize
            };
            // For isoquinoline, pos 1 is adjacent to bridgehead (the C between N and BH).
            let start_pos = if name == "isoquinoline" {
                let np = het_ring.iter().position(|&a| mol.atoms[a].element == "N")?;
                let c_adj_bh = [1isize, -1isize].into_iter().find_map(|d| {
                    let p = (np as isize + d).rem_euclid(n_h as isize) as usize;
                    if adj[het_ring[p]].iter().any(|&(x, _)| bhs.contains(&x)) {
                        Some(p)
                    } else {
                        None
                    }
                })?;
                c_adj_bh
            } else {
                hp
            };
            let wdir = if bhs.contains(&het_ring[(start_pos + 1) % n_h]) {
                -1isize
            } else {
                let _ = dir;
                1isize
            };
            let mut seen = HashSet::new();
            for k in 0..n_h {
                let a = het_ring
                    [(start_pos as isize + k as isize * wdir).rem_euclid(n_h as isize) as usize];
                if !bhs.contains(&a) {
                    order.push(a);
                    seen.insert(a);
                }
            }
            // Standard IUPAC P-25.3.3 fused bicyclic numbering skips bridgeheads:
            // non-BH atoms occupy locants 1..=k (e.g. quinoline: 1..4 then 5..8), and
            // the two fusion bridgeheads follow at the end (4a, 8a).
            let last_het = *order.last()?;
            let bh_next = *bhs
                .iter()
                .find(|&&bh| adj[last_het].iter().any(|&(x, _)| x == bh))?;
            let bh_other = *bhs.iter().find(|&&bh| bh != bh_next)?;
            // Walk benzene ring from bh_next around non-BH carbons to bh_other.
            let mut cur = bh_next;
            let mut prev = last_het;
            while cur != bh_other {
                let nxt = adj[cur]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| bz_s.contains(&x) && x != prev && !hr_s.contains(&x))?;
                order.push(nxt);
                seen.insert(nxt);
                prev = cur;
                cur = nxt;
                if !adj[cur]
                    .iter()
                    .any(|&(x, _)| bz_s.contains(&x) && !seen.contains(&x) && x != bh_other)
                {
                    break;
                }
            }
            order.push(bh_next);
            order.push(bh_other);
            if order.len() == rset.len() {
                Some(order)
            } else {
                None
            }
        }
        "naphthalene" => {
            if bhs.len() != 2 {
                return None;
            }
            let r0 = &rings[0];
            let r1 = &rings[1];
            let r0s: HashSet<usize> = r0.iter().copied().collect();
            let r1s: HashSet<usize> = r1.iter().copied().collect();
            // Start at alpha-carbon adjacent to bhs[0], walk non-BH of r0 -> bh0 -> non-BH of r1 -> bh1.
            let bh0 = bhs[0];
            let bh1 = bhs[1];
            let walk_ring =
                |rs: &HashSet<usize>, start_bh: usize, end_bh: usize| -> Option<Vec<usize>> {
                    let mut path = Vec::new();
                    let mut cur = adj[start_bh]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| rs.contains(&x) && x != end_bh)?;
                    let mut prev = start_bh;
                    while cur != end_bh {
                        path.push(cur);
                        let nxt = adj[cur]
                            .iter()
                            .map(|&(x, _)| x)
                            .find(|&x| rs.contains(&x) && x != prev)?;
                        prev = cur;
                        cur = nxt;
                    }
                    Some(path)
                };
            let p0 = walk_ring(&r0s, bh1, bh0)?;
            let p1 = walk_ring(&r1s, bh0, bh1)?;
            let mut ord = Vec::with_capacity(10);
            ord.extend_from_slice(&p0);
            ord.extend_from_slice(&p1);
            ord.push(bh0);
            ord.push(bh1);
            if ord.len() == 10 {
                Some(ord)
            } else {
                None
            }
        }
        "anthracene" => {
            if bhs.len() != 4 || rings.len() != 3 {
                return None;
            }
            let bh_set: HashSet<usize> = bhs.iter().copied().collect();
            let mut meso: Vec<usize> = rset
                .iter()
                .copied()
                .filter(|&a| {
                    !bh_set.contains(&a)
                        && adj[a].iter().filter(|&&(x, _)| bh_set.contains(&x)).count() == 2
                })
                .collect();
            meso.sort_unstable();
            if meso.len() != 2 {
                return None;
            }
            let (m0, m1) = (meso[0], meso[1]);
            let mut outer: Vec<&Vec<usize>> = rings
                .iter()
                .filter(|r| !r.contains(&m0) && !r.contains(&m1))
                .collect();
            if outer.len() != 2 {
                return None;
            }
            outer.sort_by_key(|r| r.iter().copied().min().unwrap_or(usize::MAX));
            let r0s: HashSet<usize> = outer[0].iter().copied().collect();
            let r1s: HashSet<usize> = outer[1].iter().copied().collect();
            let walk_outer = |rs: &HashSet<usize>,
                              start_m: usize,
                              end_m: usize|
             -> Option<(Vec<usize>, usize, usize)> {
                let bh_s = adj[start_m]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rs.contains(&x) && bh_set.contains(&x))?;
                let bh_e = adj[end_m]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rs.contains(&x) && bh_set.contains(&x))?;
                let mut cur = adj[bh_s]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rs.contains(&x) && x != bh_e)?;
                let mut prev = bh_s;
                let mut path = Vec::with_capacity(4);
                while cur != bh_e {
                    path.push(cur);
                    let nxt = adj[cur]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| rs.contains(&x) && x != prev)?;
                    prev = cur;
                    cur = nxt;
                }
                if path.len() == 4 {
                    Some((path, bh_s, bh_e))
                } else {
                    None
                }
            };
            // Standard IUPAC P-25.3.3 anthracene numbering: 1..4 (outer 0), 5..8 (outer 1),
            // 9 (m0), 10 (m1), followed by bridgeheads 4a (adj c4,m1), 8a (adj c8,m0),
            // 9a (adj c1,m0), 10a (adj c5,m1).
            let (p0, bh9a, bh4a) = walk_outer(&r0s, m0, m1)?;
            let (p1, bh10a, bh8a) = walk_outer(&r1s, m1, m0)?;
            let mut ord = Vec::with_capacity(14);
            ord.extend_from_slice(&p0);
            ord.extend_from_slice(&p1);
            ord.push(m0);
            ord.push(m1);
            ord.extend_from_slice(&[bh4a, bh8a, bh9a, bh10a]);
            if ord.len() == 14 {
                Some(ord)
            } else {
                None
            }
        }
        "9H-carbazole" => {
            if bhs.len() != 4 || rings.len() != 3 {
                return None;
            }
            let bh_set: HashSet<usize> = bhs.iter().copied().collect();
            let n_atom = *rset.iter().find(|&&a| mol.atoms[a].element == "N")?;
            let mut bh_n_list: Vec<usize> = adj[n_atom]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| bh_set.contains(&x))
                .collect();
            bh_n_list.sort_unstable();
            if bh_n_list.len() != 2 {
                return None;
            }
            let walk_bz = |bh_n: usize| -> Option<(Vec<usize>, usize)> {
                let mut cur = adj[bh_n]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| rset.contains(&x) && x != n_atom && !bh_set.contains(&x))?;
                let mut prev = bh_n;
                let mut path = Vec::with_capacity(4);
                while !bh_set.contains(&cur) {
                    path.push(cur);
                    let nxt = adj[cur]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| rset.contains(&x) && x != prev)?;
                    prev = cur;
                    cur = nxt;
                }
                if path.len() == 4 {
                    Some((path, cur))
                } else {
                    None
                }
            };
            // Standard IUPAC P-25.3.3 9H-carbazole numbering: 1..4 (from 9a to 4a),
            // 5..8 (from 4b to 8a), 9 (N), followed by bridgeheads 4a, 4b, 8a, 9a.
            let (p0, bh4a) = walk_bz(bh_n_list[0])?;
            let (mut p1, bh4b) = walk_bz(bh_n_list[1])?;
            p1.reverse();
            let mut ord = Vec::with_capacity(13);
            ord.extend_from_slice(&p0);
            ord.extend_from_slice(&p1);
            ord.push(n_atom);
            ord.extend_from_slice(&[bh4a, bh4b, bh_n_list[1], bh_n_list[0]]);
            if ord.len() == 13 {
                Some(ord)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_fused_core_graph(
    mol: &AnalytMol,
    rings: &[Vec<usize>],
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
) -> Option<(&'static str, Vec<usize>)> {
    let mut ring_union: Vec<usize> = Vec::new();
    for r in rings {
        for &a in r {
            if !ring_union.contains(&a) {
                ring_union.push(a);
            }
        }
    }
    if !ring_union.iter().all(|&a| arom_atoms[a]) {
        return None;
    }
    let rset: HashSet<usize> = ring_union.iter().copied().collect();
    let n_c = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_n = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let n_o = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_s = ring_union
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();
    let rdeg = |a: usize| adj[a].iter().filter(|&&(x, _)| rset.contains(&x)).count();
    let n_rings = rings.len();

    let tname = match (n_rings, ring_union.len(), n_c, n_n, n_o, n_s) {
        (2, 10, 10, 0, 0, 0) => "naphthalene",
        (2, 10, 9, 1, 0, 0) => {
            let na = *ring_union.iter().find(|&&a| mol.atoms[a].element == "N")?;
            let adj_bh = adj[na]
                .iter()
                .any(|&(x, _)| rset.contains(&x) && rdeg(x) >= 3);
            if adj_bh {
                "quinoline"
            } else {
                "isoquinoline"
            }
        }
        (2, 10, 8, 2, 0, 0) => {
            let ns: Vec<usize> = ring_union
                .iter()
                .copied()
                .filter(|&a| mol.atoms[a].element == "N")
                .collect();
            let both = ns.iter().all(|&na| {
                adj[na]
                    .iter()
                    .any(|&(x, _)| rset.contains(&x) && rdeg(x) >= 3)
            });
            if both {
                "quinoxaline"
            } else {
                "quinazoline"
            }
        }
        (2, 9, 8, 1, 0, 0) => "1H-indole",
        (2, 9, 8, 0, 1, 0) => "1-benzofuran",
        (2, 9, 8, 0, 0, 1) => "1-benzothiophene",
        (2, 9, 7, 2, 0, 0) => {
            let ns: Vec<usize> = ring_union
                .iter()
                .copied()
                .filter(|&a| mol.atoms[a].element == "N")
                .collect();
            if ns.len() == 2 && mol.bond_between(ns[0], ns[1]).is_some() {
                "1H-indazole"
            } else {
                "1H-benzimidazole"
            }
        }
        (2, 9, 7, 1, 1, 0) => "1,3-benzoxazole",
        (2, 9, 7, 1, 0, 1) => "1,3-benzothiazole",
        (3, 14, 14, 0, 0, 0) => "anthracene",
        (3, 13, 12, 1, 0, 0) => "9H-carbazole",
        _ => return None,
    };
    let ord = canonical_template_order(tname, mol)?;
    Some((tname, ord))
}

fn try_name_r8b_fused_general(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    if rings.len() < 2 {
        return None;
    }
    let (tname, order) = match_fused_core_graph(mol, rings, adj, arom_atoms)?;
    let rset: HashSet<usize> = order.iter().copied().collect();
    let (fg_kind, fg_sites) = detect_ring_fg_sites(mol, &rset, adj, stereo);
    // P-41 seniority: if the fused ring has NO direct ring suffix (`fg_kind.is_none()`),
    // yield whenever an acyclic side chain carries a suffix-eligible functional group
    // (e.g. `2-(1H-indol-3-yl)ethanoic acid`, `1-(quinolin-3-yl)ethan-1-one`).
    // Also yield when the ring only carries a lactam/ketone/alcohol (rank >= 5) and an
    // acyclic carbon outside the ring carries a strictly higher-seniority FG (acid/sulfonic/ester).
    if fg_kind.is_none() || fg_kind >= Some(RingFgKind::Amide) {
        let check_strict_higher = fg_kind.is_some();
        let has_acyc_senior = (0..mol.atoms.len()).any(|i| {
            if rset.contains(&i) {
                return false;
            }
            match mol.atoms[i].element.as_str() {
                "C" => {
                    let dbl_o = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                    let sgl_o = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
                    let tri_n = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
                    if check_strict_higher {
                        dbl_o && sgl_o
                    } else {
                        dbl_o || tri_n
                    }
                }
                "S" if check_strict_higher => {
                    adj[i]
                        .iter()
                        .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                        .count()
                        >= 2
                        && adj[i].iter().any(|&(x, bi)| {
                            mol.atoms[x].element == "O"
                                && mol.bonds[bi].order == 1
                                && adj[x]
                                    .iter()
                                    .all(|&(y, _)| y == i || mol.atoms[y].element == "H")
                        })
                }
                "O" if !check_strict_higher => {
                    adj[i].iter().all(|&(x, _)| {
                        mol.atoms[x].element == "H"
                            || (!rset.contains(&x)
                                && !matches!(mol.atoms[x].element.as_str(), "N" | "S" | "P"))
                    }) && adj[i]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count()
                        == 1
                }
                _ => false,
            }
        });
        if has_acyc_senior {
            return None;
        }
    }
    let skip_set: HashSet<usize> = fg_sites
        .iter()
        .flat_map(|s| s.skip_atoms.iter().copied())
        .collect();
    // Enumerate all canonical symmetry orientations for symmetric fused parents so
    // substituents/FGs always receive strictly lowest IUPAC locants regardless of atom order.
    let candidate_orders: Vec<Vec<usize>> = if tname == "naphthalene" && order.len() == 10 {
        let (a0, a1, a2, a3, b0, b1, b2, b3, bh0, bh1) = (
            order[0], order[1], order[2], order[3], order[4], order[5], order[6], order[7],
            order[8], order[9],
        );
        vec![
            vec![a0, a1, a2, a3, b0, b1, b2, b3, bh0, bh1],
            vec![a3, a2, a1, a0, b3, b2, b1, b0, bh1, bh0],
            vec![b0, b1, b2, b3, a0, a1, a2, a3, bh1, bh0],
            vec![b3, b2, b1, b0, a3, a2, a1, a0, bh0, bh1],
        ]
    } else if tname == "anthracene" && order.len() == 14 {
        let (a0, a1, a2, a3, b0, b1, b2, b3, m9, m10, bh4a, bh8a, bh9a, bh10a) = (
            order[0], order[1], order[2], order[3], order[4], order[5], order[6], order[7],
            order[8], order[9], order[10], order[11], order[12], order[13],
        );
        vec![
            vec![
                a0, a1, a2, a3, b0, b1, b2, b3, m9, m10, bh4a, bh8a, bh9a, bh10a,
            ],
            vec![
                a3, a2, a1, a0, b3, b2, b1, b0, m10, m9, bh9a, bh10a, bh4a, bh8a,
            ],
            vec![
                b3, b2, b1, b0, a3, a2, a1, a0, m9, m10, bh10a, bh9a, bh8a, bh4a,
            ],
            vec![
                b0, b1, b2, b3, a0, a1, a2, a3, m10, m9, bh8a, bh4a, bh10a, bh9a,
            ],
        ]
    } else if tname == "9H-carbazole" && order.len() == 13 {
        let (c1, c2, c3, c4, c5, c6, c7, c8, n9, bh4a, bh4b, bh8a, bh9a) = (
            order[0], order[1], order[2], order[3], order[4], order[5], order[6], order[7],
            order[8], order[9], order[10], order[11], order[12],
        );
        vec![
            order,
            vec![c8, c7, c6, c5, c4, c3, c2, c1, n9, bh4b, bh4a, bh9a, bh8a],
        ]
    } else if tname == "quinoxaline" && order.len() == 10 {
        let (n1, c2, c3, n4, c5, c6, c7, c8, bh4a, bh8a) = (
            order[0], order[1], order[2], order[3], order[4], order[5], order[6], order[7],
            order[8], order[9],
        );
        vec![order, vec![n4, c3, c2, n1, c8, c7, c6, c5, bh8a, bh4a]]
    } else {
        vec![order]
    };
    let mut best_key: Option<(Vec<usize>, Vec<usize>)> = None;
    let mut best_name: Option<String> = None;
    for ord in &candidate_orders {
        let mut all_subs: Vec<(String, String)> = Vec::new();
        let mut sub_locs: Vec<usize> = Vec::new();
        let mut ok = true;
        for (idx, &ra) in ord.iter().enumerate() {
            for &(nb, bi) in &adj[ra] {
                if rset.contains(&nb) || skip_set.contains(&nb) || mol.atoms[nb].element == "H" {
                    continue;
                }
                if mol.bonds[bi].order == 2 {
                    let el = mol.atoms[nb].element.as_str();
                    let term = adj[nb]
                        .iter()
                        .all(|&(y, _)| y == ra || mol.atoms[y].element == "H");
                    let sn = match (el, term) {
                        ("O", true) => Some("oxo".to_string()),
                        ("S", true) => Some("sulfanylidene".to_string()),
                        ("C", true) => Some("methylidene".to_string()),
                        _ => None,
                    };
                    if let Some(s) = sn {
                        all_subs.push(((idx + 1).to_string(), s));
                        sub_locs.push(idx + 1);
                        continue;
                    }
                    ok = false;
                    break;
                } else if mol.bonds[bi].order != 1 {
                    ok = false;
                    break;
                }
                if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                    all_subs.push(((idx + 1).to_string(), sn));
                    sub_locs.push(idx + 1);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut fg_locs: Vec<usize> = fg_sites
            .iter()
            .filter_map(|s| ord.iter().position(|&a| a == s.ring_atom).map(|p| p + 1))
            .collect();
        fg_locs.sort_unstable();
        sub_locs.sort_unstable();
        if fg_kind == Some(RingFgKind::Amide) {
            for sn in &fg_sites[0].amide_n_subs {
                all_subs.push(("N".to_string(), sn.clone()));
            }
        }
        let key = (fg_locs.clone(), sub_locs);
        if best_key.as_ref().is_none_or(|b| key < *b) {
            let ester_alkyl = fg_sites.first().and_then(|s| s.ester_alkyl.as_deref());
            let name =
                format_ring_parent_with_fg(tname, fg_kind, &fg_locs, ester_alkyl, false, &all_subs);
            best_key = Some(key);
            best_name = Some(name);
        }
    }
    best_name
}

fn try_parse_r8b_fused(core: &str) -> Result<Option<AnalytMol>, String> {
    let (ester_opt, body) = if core.contains("carboxylate") {
        let Some((ea, rest)) = core.split_once(' ') else {
            return Ok(None);
        };
        (Some(ea), rest)
    } else {
        (None, core)
    };
    for &(tname, smi) in fused_templates() {
        let tl = tname.to_ascii_lowercase();
        let tl_elided = tl.strip_suffix('e').unwrap_or(&tl);
        let (pos, matched_len) = if let Some(p) = body.find(&tl) {
            (p, tl.len())
        } else if let Some(p) = body.find(tl_elided) {
            let after_e = &body[p + tl_elided.len()..];
            if after_e.starts_with('-')
                && (after_e.ends_with("ol")
                    || after_e.ends_with("one")
                    || after_e.ends_with("amine"))
            {
                (p, tl_elided.len())
            } else {
                continue;
            }
        } else {
            continue;
        };
        let prefix = body[..pos].trim_end_matches('-');
        let suffix = &body[pos + matched_len..];
        if (!suffix.is_empty() && !suffix.starts_with('-'))
            || suffix.contains(')')
            || suffix.contains(']')
            || suffix.contains('}')
            || suffix.ends_with("-yl")
            || prefix.ends_with('(')
            || prefix.ends_with('[')
            || prefix.ends_with('{')
        {
            continue;
        }
        let mut mol = AnalytMol::from_smiles(smi)?;
        mol.perceive_aromaticity();
        let order = canonical_template_order(tname, &mol)
            .ok_or_else(|| format!("cannot build canonical order for '{tname}'"))?;
        let (n_subs, num_subs) = split_prefix_n_and_numeric(prefix)?;
        apply_ring_suffix_to_mol(&mut mol, &order, suffix, ester_opt, &n_subs)?;
        for (loc, sub) in num_subs {
            if loc == 0 || loc > order.len() {
                return Err(format!("invalid locant {loc} for '{tname}'"));
            }
            attach_substituent(&mut mol, order[loc - 1], &sub)?;
        }
        // Fail closed if dearomatization/substitution left any neutral C > 4 or neutral N > 3.
        for (ai, a) in mol.atoms.iter().enumerate() {
            if a.formal_charge != 0 {
                continue;
            }
            let sum_ord: f64 = mol
                .bonds
                .iter()
                .filter(|b| b.a == ai || b.b == ai)
                .map(|b| {
                    if b.aromatic {
                        // Aromatic pyrrole/indole-type N has two aromatic single-order bonds (sum=2),
                        // allowing an exocyclic single substituent (e.g. 1-methyl-1H-indole) at valence 3.
                        if a.element == "N" {
                            1.0
                        } else {
                            1.5
                        }
                    } else {
                        f64::from(b.order)
                    }
                })
                .sum();
            let max_v = match a.element.as_str() {
                "C" => 4.5,
                "N" => 3.5,
                _ => continue,
            };
            if sum_ord > max_v {
                return Err(format!(
                    "over-valent {} atom ({sum_ord}) while parsing '{core}'",
                    a.element
                ));
            }
        }
        return Ok(Some(mol));
    }
    Ok(None)
}

// --- R8b-3: General monocyclic replacement rings (3..=12, saturated/unsaturated, lactones/lactams/diones) ---

fn mono_retained_name(
    mol: &AnalytMol,
    ring: &[usize],
    n_o: usize,
    n_s: usize,
    n_n: usize,
    no_dbl: bool,
) -> Option<&'static str> {
    if !no_dbl {
        return None;
    }
    let n = ring.len();
    match (n, n_o, n_s, n_n) {
        (3, 1, 0, 0) => Some("oxirane"),
        (3, 0, 1, 0) => Some("thiirane"),
        (3, 0, 0, 1) => Some("aziridine"),
        (4, 1, 0, 0) => Some("oxetane"),
        (4, 0, 1, 0) => Some("thietane"),
        (4, 0, 0, 1) => Some("azetidine"),
        (5, 1, 0, 0) => Some("oxolane"),
        (5, 0, 1, 0) => Some("thiolane"),
        (5, 0, 0, 1) => Some("pyrrolidine"),
        (5, 2, 0, 0) => {
            let ops: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "O")
                .map(|(i, _)| i)
                .collect();
            if ops.len() == 2 && (ops[1] - ops[0]).min(5 - (ops[1] - ops[0])) == 2 {
                Some("1,3-dioxolane")
            } else {
                None
            }
        }
        (6, 1, 0, 0) => Some("oxane"),
        (6, 0, 1, 0) => Some("thiane"),
        (6, 0, 0, 1) => Some("piperidine"),
        (6, 0, 0, 2) => {
            let nps: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                .map(|(i, _)| i)
                .collect();
            if nps.len() == 2 && (nps[1] - nps[0]) == 3 {
                Some("piperazine")
            } else {
                None
            }
        }
        (6, 2, 0, 0) => {
            let ops: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "O")
                .map(|(i, _)| i)
                .collect();
            if ops.len() == 2 {
                let d = (ops[1] - ops[0]).min(6 - (ops[1] - ops[0]));
                match d {
                    2 => Some("1,3-dioxane"),
                    3 => Some("1,4-dioxane"),
                    _ => None,
                }
            } else {
                None
            }
        }
        (6, 1, 0, 1) => {
            let op = ring.iter().position(|&a| mol.atoms[a].element == "O")?;
            let np = ring.iter().position(|&a| mol.atoms[a].element == "N")?;
            let d = (op as isize - np as isize)
                .unsigned_abs()
                .min(6 - (op as isize - np as isize).unsigned_abs());
            if d == 3 {
                Some("morpholine")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn try_name_r8b_mono_replacement_ring(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    arom_atoms: &[bool],
) -> Option<String> {
    let n = ring.len();
    if !(3..=12).contains(&n) || ring.iter().all(|&a| arom_atoms[a]) {
        return None;
    }
    if ring
        .iter()
        .any(|&a| !matches!(mol.atoms[a].element.as_str(), "C" | "O" | "S" | "N"))
    {
        return None;
    }
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let n_o = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_s = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();
    let n_n = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    if n_o + n_s + n_n == 0 && n < 3 {
        return None;
    }
    let (fg_kind, fg_sites) = detect_ring_fg_sites(mol, &rset, adj, stereo);
    // R9-3.4: Emit Hantzsch-Widman `4H-1,3-dioxin-4-one` for 6-ring 1,3-dioxin-4-ones
    // (O1-C2-O3-C4(=O)-C5=C6) instead of `dioxacyclohex-en-one`.
    if n == 6
        && n_o == 2
        && n_s == 0
        && n_n == 0
        && fg_kind == Some(RingFgKind::Ketone)
        && fg_sites.len() == 1
    {
        let ops: Vec<usize> = (0..6)
            .filter(|&i| mol.atoms[ring[i]].element == "O")
            .collect();
        let d_oo = (ops[1] - ops[0]).min(6 - (ops[1] - ops[0]));
        let c4 = fg_sites[0].ring_atom;
        let dbl_cnt = (0..6)
            .filter(|&i| {
                mol.bond_between(ring[i], ring[(i + 1) % 6])
                    .is_some_and(|bi| mol.bonds[bi].order == 2)
            })
            .count();
        if d_oo == 2 && dbl_cnt == 1 {
            for &op in &ops {
                for dir in [1isize, -1isize] {
                    let ord: Vec<usize> = (0..6)
                        .map(|k| ring[(op as isize + k as isize * dir).rem_euclid(6) as usize])
                        .collect();
                    if mol.atoms[ord[2]].element == "O" && ord[3] == c4 {
                        let skip_set: HashSet<usize> = fg_sites
                            .iter()
                            .flat_map(|s| s.skip_atoms.iter().copied())
                            .collect();
                        let mut subs: Vec<(String, String)> = Vec::new();
                        let mut ok = true;
                        for (idx, &ra) in ord.iter().enumerate() {
                            for &(nb, bi) in &adj[ra] {
                                if rset.contains(&nb)
                                    || skip_set.contains(&nb)
                                    || mol.atoms[nb].element == "H"
                                {
                                    continue;
                                }
                                if mol.bonds[bi].order != 1 {
                                    ok = false;
                                    break;
                                }
                                if let Some(sn) =
                                    describe_substituent_ex(mol, nb, ra, adj, stereo, 0)
                                {
                                    subs.push(((idx + 1).to_string(), sn));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if ok {
                            let pref = format_str_loc_subs(&subs);
                            let sep = if pref.is_empty() { "" } else { "-" };
                            return Some(format!("{pref}{sep}4H-1,3-dioxin-4-one"));
                        }
                    }
                }
            }
        }
    }
    // Defer pyranose monosaccharides (oxane-2,3,4,5-tetrol + -CH2OH) to the stereochemical
    // pyranose namer in `try_name_saturated_monocycle` so all 5 CIP descriptors are preserved.
    if n == 6
        && n_o == 1
        && n_s == 0
        && n_n == 0
        && fg_kind == Some(RingFgKind::Alcohol)
        && fg_sites.len() == 4
        && mol.atoms.iter().filter(|a| a.element == "C").count() == 6
        && mol.atoms.iter().filter(|a| a.element == "O").count() == 6
    {
        return None;
    }
    let skip_set: HashSet<usize> = fg_sites
        .iter()
        .flat_map(|s| s.skip_atoms.iter().copied())
        .collect();
    let has_tri = (0..n).any(|i| {
        mol.bond_between(ring[i], ring[(i + 1) % n])
            .is_some_and(|bi| mol.bonds[bi].order == 3)
    });
    if has_tri {
        return None;
    }
    let dbl_edges: Vec<(usize, usize)> = (0..n)
        .filter_map(|i| {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            if mol
                .bond_between(a, b)
                .is_some_and(|bi| mol.bonds[bi].order == 2)
            {
                Some((a, b))
            } else {
                None
            }
        })
        .collect();
    let no_dbl = dbl_edges.is_empty();
    let retained = mono_retained_name(mol, ring, n_o, n_s, n_n, no_dbl);
    let mut best_key: Option<RingLocKey> = None;
    let mut best_name: Option<String> = None;
    let stem = alkane_stem(n);

    for start in 0..n {
        for dir in [1isize, -1isize] {
            let order: Vec<usize> = (0..n)
                .map(|k| ring[(start as isize + k as isize * dir).rem_euclid(n as isize) as usize])
                .collect();
            // For retained names, anchor heteroatom priority at position 1 (e.g., O for morpholine).
            if retained.is_some() {
                let p0 = match mol.atoms[order[0]].element.as_str() {
                    "O" => 0,
                    "S" => 1,
                    "N" => 2,
                    _ => 9,
                };
                if p0 >= 9 {
                    continue;
                }
                let min_p = [n_o > 0, n_s > 0, n_n > 0]
                    .iter()
                    .position(|&x| x)
                    .unwrap_or(9);
                if p0 != min_p {
                    continue;
                }
            }
            let pos_of = |a: usize| order.iter().position(|&x| x == a).map(|p| p + 1);
            let mut fg_locs: Vec<usize> = fg_sites
                .iter()
                .filter_map(|s| pos_of(s.ring_atom))
                .collect();
            fg_locs.sort_unstable();
            let mut het_locs: Vec<(usize, &str)> = Vec::new();
            for (i, &a) in order.iter().enumerate() {
                match mol.atoms[a].element.as_str() {
                    "O" => het_locs.push((i + 1, "oxa")),
                    "S" => het_locs.push((i + 1, "thia")),
                    "N" => het_locs.push((i + 1, "aza")),
                    _ => {}
                }
            }
            let mut het_nums: Vec<usize> = het_locs.iter().map(|&(l, _)| l).collect();
            het_nums.sort_unstable();
            let mut dbl_locs: Vec<usize> = dbl_edges
                .iter()
                .filter_map(|&(a, b)| {
                    let pa = pos_of(a)?;
                    let pb = pos_of(b)?;
                    let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
                    if lo == 1 && hi == n {
                        Some(n)
                    } else {
                        Some(lo)
                    }
                })
                .collect();
            dbl_locs.sort_unstable();
            let mut subs: Vec<(String, String)> = Vec::new();
            let mut sub_locs: Vec<usize> = Vec::new();
            let mut ok = true;
            for (i, &ra) in order.iter().enumerate() {
                for &(nb, bi) in &adj[ra] {
                    if rset.contains(&nb) || skip_set.contains(&nb) || mol.atoms[nb].element == "H"
                    {
                        continue;
                    }
                    if mol.bonds[bi].order == 2 {
                        let el = mol.atoms[nb].element.as_str();
                        let term = adj[nb]
                            .iter()
                            .all(|&(y, _)| y == ra || mol.atoms[y].element == "H");
                        let sn = match (el, term) {
                            ("O", true) => Some("oxo".to_string()),
                            ("S", true) => Some("sulfanylidene".to_string()),
                            ("C", true) => Some("methylidene".to_string()),
                            _ => None,
                        };
                        if let Some(s) = sn {
                            subs.push(((i + 1).to_string(), s));
                            sub_locs.push(i + 1);
                            continue;
                        }
                        ok = false;
                        break;
                    } else if mol.bonds[bi].order != 1 {
                        ok = false;
                        break;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                        subs.push(((i + 1).to_string(), sn));
                        sub_locs.push(i + 1);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            sub_locs.sort_unstable();
            if fg_kind == Some(RingFgKind::Amide) {
                for sn in &fg_sites[0].amide_n_subs {
                    subs.push(("N".to_string(), sn.clone()));
                }
            }
            let key = (
                het_nums.clone(),
                fg_locs.clone(),
                dbl_locs.clone(),
                sub_locs,
            );
            if best_key.as_ref().is_none_or(|b| key < *b) {
                let parent_base = if let Some(ret) = retained {
                    ret.to_string()
                } else {
                    let unsat = if dbl_locs.is_empty() {
                        "ane".to_string()
                    } else {
                        let lcsv = dbl_locs
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        let euphonic_a = if dbl_locs.len() >= 2 { "a" } else { "" };
                        format!("{euphonic_a}-{lcsv}-{}ene", mult_prefix(dbl_locs.len()))
                    };
                    let hp = format_het_prefixes(&het_locs);
                    if hp.is_empty() {
                        format!("cyclo{stem}{unsat}")
                    } else {
                        format!("{hp}cyclo{stem}{unsat}")
                    }
                };
                let ester_alkyl = fg_sites.first().and_then(|s| s.ester_alkyl.as_deref());
                let st_p = format_ordered_ring_stereo(&order, stereo);
                let name = format!(
                    "{st_p}{}",
                    format_ring_parent_with_fg(
                        &parent_base,
                        fg_kind,
                        &fg_locs,
                        ester_alkyl,
                        no_dbl,
                        &subs,
                    )
                );
                best_key = Some(key);
                best_name = Some(name);
            }
        }
    }
    best_name
}

fn format_ordered_ring_stereo(order: &[usize], stereo: &PerceivedStereo) -> String {
    let mut descs: Vec<String> = Vec::new();
    for (i, &a) in order.iter().enumerate() {
        if let Some(&ch) = stereo.atom_rs.get(&a) {
            descs.push(format!("{}{}", i + 1, ch));
        }
    }
    if descs.is_empty() {
        String::new()
    } else {
        format!("({})-", descs.join(","))
    }
}

fn apply_ordered_ring_stereo(
    mol: &mut AnalytMol,
    order: &[usize],
    stereo_descs: &[(Option<usize>, char)],
) {
    for (loc_opt, ch) in stereo_descs {
        if let Some(loc) = loc_opt {
            if *loc >= 1 && *loc <= order.len() {
                mol.atoms[order[*loc - 1]].stereo_tag = match ch {
                    'R' | 'r' => crate::chem_analyt::AtomStereoTag::R,
                    'S' | 's' => crate::chem_analyt::AtomStereoTag::S,
                    _ => continue,
                };
            }
        }
    }
}

fn try_parse_r8b_mono_replacement_ring(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    let (ester_opt, body) = if core.contains("carboxylate") {
        let Some((ea, rest)) = core.split_once(' ') else {
            return Ok(None);
        };
        (Some(ea), rest)
    } else {
        (None, core)
    };
    // 1. Check retained monocyclic heterocycles with senior suffixes (-ol, -one, -carbaldehyde, etc.).
    for (parent, smi) in [
        ("oxirane", "C1CO1"),
        ("oxiran", "C1CO1"),
        ("thiirane", "C1CS1"),
        ("thiiran", "C1CS1"),
        ("aziridine", "C1CN1"),
        ("aziridin", "C1CN1"),
        ("oxetane", "C1COC1"),
        ("oxetan", "C1COC1"),
        ("thietane", "C1CSC1"),
        ("thietan", "C1CSC1"),
        ("azetidine", "C1CNC1"),
        ("azetidin", "C1CNC1"),
        ("1,3-dioxolane", "C1COCO1"),
        ("1,3-dioxolan", "C1COCO1"),
        ("oxolane", "C1CCOC1"),
        ("oxolan", "C1CCOC1"),
        ("thiolane", "C1CCSC1"),
        ("thiolan", "C1CCSC1"),
        ("pyrrolidine", "C1CCNC1"),
        ("pyrrolidin", "C1CCNC1"),
        ("1,3-dioxane", "C1COCOC1"),
        ("1,4-dioxane", "C1COCCO1"),
        ("oxane", "C1CCOCC1"),
        ("oxan", "C1CCOCC1"),
        ("thiane", "C1CCSCC1"),
        ("thian", "C1CCSCC1"),
        ("piperidine", "C1CCNCC1"),
        ("piperidin", "C1CCNCC1"),
        ("piperazine", "C1CNCCN1"),
        ("piperazin", "C1CNCCN1"),
        ("morpholine", "C1COCCN1"),
        ("morpholin", "C1COCCN1"),
    ] {
        if let Some(pos) = body.find(parent) {
            let after = &body[pos + parent.len()..];
            let prefix = body[..pos].trim_end_matches('-');
            if !after.starts_with('-')
                || prefix.ends_with('(')
                || prefix.ends_with('[')
                || prefix.ends_with('{')
                || after.contains(')')
                || after.contains(']')
                || after.contains('}')
                || after.ends_with("-yl")
            {
                continue;
            }
            let mut mol = AnalytMol::from_smiles(smi)?;
            let rings = mol.sssr_rings();
            let ring = rings[0].clone();
            let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
                "O" => 0usize,
                "S" => 1,
                "N" => 2,
                _ => 9,
            };
            let n_r = ring.len();
            let ap = (0..n_r).min_by_key(|&i| het_prio(ring[i])).unwrap_or(0);
            let fwd_hets: Vec<usize> = (0..n_r)
                .filter(|&k| mol.atoms[ring[(ap + k) % n_r]].element != "C")
                .collect();
            let rev_hets: Vec<usize> = (0..n_r)
                .filter(|&k| mol.atoms[ring[(ap + n_r - k) % n_r]].element != "C")
                .collect();
            let dir: isize = if rev_hets < fwd_hets { -1 } else { 1 };
            let order: Vec<usize> = (0..n_r)
                .map(|k| ring[(ap as isize + k as isize * dir).rem_euclid(n_r as isize) as usize])
                .collect();
            let (n_subs, num_subs) = split_prefix_n_and_numeric(prefix)?;
            apply_ring_suffix_to_mol(&mut mol, &order, after, ester_opt, &n_subs)?;
            for (loc, sub) in num_subs {
                if loc == 0 || loc > order.len() {
                    return Err(format!("invalid locant {loc} for '{parent}'"));
                }
                attach_substituent(&mut mol, order[loc - 1], &sub)?;
            }
            apply_ordered_ring_stereo(&mut mol, &order, stereo_descs);
            return Ok(Some(mol));
        }
    }
    // 2. Check replacement monocycles `<subs><hets>cyclo<stem><unsat><suffix>`.
    let Some(cpos) = body.find("cyclo") else {
        return Ok(None);
    };
    let before = body[..cpos].trim_end_matches('-');
    let after_cyclo = &body[cpos + 5..];
    let mut stems: Vec<(usize, String)> = (3..=12).map(|n| (n, alkane_stem(n))).collect();
    stems.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| b.0.cmp(&a.0)));
    let mut found_stem: Option<(usize, usize)> = None;
    for (n, st) in stems {
        if after_cyclo.starts_with(&st) {
            found_stem = Some((n, st.len()));
            break;
        }
    }
    let Some((ring_n, se)) = found_stem else {
        return Ok(None);
    };
    let (het_list, sub_prefix) = extract_trailing_het_prefixes(before);
    // Only take over from plain cycloalkane parser if there are heteroatoms OR senior suffix OR ester.
    let tail = &after_cyclo[se..];
    if het_list.is_empty()
        && ester_opt.is_none()
        && !tail.contains("carboxylic")
        && !tail.contains("carboxamide")
        && !tail.contains("carbaldehyde")
        && !tail.contains("carbonitrile")
        && !tail.contains("dione")
        && !tail.contains("dien")
        && !tail.contains("en-")
    {
        return Ok(None);
    }
    let mut mol = AnalytMol::new();
    let mut order = Vec::with_capacity(ring_n);
    for _ in 0..ring_n {
        order.push(mol.add_atom(AnalytAtom::new("C")));
    }
    for i in 0..ring_n {
        mol.add_bond(AnalytBond::single(order[i], order[(i + 1) % ring_n]));
    }
    for (loc, el) in het_list {
        if loc >= 1 && loc <= ring_n {
            mol.atoms[order[loc - 1]].element = el.to_string();
        }
    }
    let mut suf_part = "";
    let mut dbl_locs: Vec<usize> = Vec::new();
    let suf_owned: String;
    if let Some(rest) = tail.strip_prefix("ane").or_else(|| tail.strip_prefix("an")) {
        if matches!(
            rest,
            "carboxylic acid"
                | "ol"
                | "one"
                | "amine"
                | "carboxamide"
                | "carbaldehyde"
                | "carbonitrile"
        ) {
            suf_owned = format!("-1-{rest}");
            suf_part = suf_owned.as_str();
        } else {
            suf_part = rest;
        }
    } else if let Some(tr) = tail.strip_prefix("a-").or_else(|| tail.strip_prefix('-')) {
        if let Some((ls, rest)) = tr.split_once('-') {
            if let Some(ep) = rest.find("en") {
                dbl_locs = parse_locant_csv(ls);
                let after_en = &rest[ep + 2..];
                suf_part = after_en.strip_prefix('e').unwrap_or(after_en);
            } else {
                suf_part = tail;
            }
        }
    } else if matches!(
        tail,
        "carboxylic acid"
            | "ol"
            | "one"
            | "amine"
            | "carboxamide"
            | "carbaldehyde"
            | "carbonitrile"
    ) {
        // Sole principal suffix without explicit "-1-" on homocyclic monocycle (e.g. cyclohexanecarboxylic acid).
        suf_owned = format!("-1-{tail}");
        suf_part = suf_owned.as_str();
    }
    for l in dbl_locs {
        if l >= 1 && l <= ring_n {
            if let Some(bi) = mol.bond_between(order[l - 1], order[l % ring_n]) {
                mol.bonds[bi].order = 2;
            }
        }
    }
    let (n_subs, num_subs) = split_prefix_n_and_numeric(sub_prefix)?;
    apply_ring_suffix_to_mol(&mut mol, &order, suf_part, ester_opt, &n_subs)?;
    for (loc, sub) in num_subs {
        if loc == 0 || loc > ring_n {
            return Err(format!("invalid replacement ring locant {loc} in '{core}'"));
        }
        attach_substituent(&mut mol, order[loc - 1], &sub)?;
    }
    apply_ordered_ring_stereo(&mut mol, &order, stereo_descs);
    Ok(Some(mol))
}

fn try_name_r8b_ring_attached_fg(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let (fg_kind, fg_sites) = detect_ring_fg_sites(mol, &rset, adj, stereo);
    let fk = fg_kind?;
    // Only dispatch here for ring-attached senior functional groups (rank <= 9), plus
    // ring diamines/polyamines (e.g. cyclohexane-1,2-diamine).
    if matches!(fk, RingFgKind::Amine) && fg_sites.len() < 2 {
        return None;
    }
    // P-41 seniority: if the ring only carries a ketone/alcohol (rank >= 8) and an acyclic
    // carbon outside the ring carries a strictly higher-seniority FG (acid/sulfonic acid/
    // ester/amide/nitrile), yield to the acyclic parent builder (e.g. ethyl 2-(1-hydroxycyclohexyl)acetate).
    if matches!(fk, RingFgKind::Ketone | RingFgKind::Alcohol) {
        let has_higher_acyc = (0..mol.atoms.len()).any(|i| {
            if rset.contains(&i) {
                return false;
            }
            match mol.atoms[i].element.as_str() {
                "C" => {
                    let dbl_o = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                    let sgl_o = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
                    let sgl_n = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 1);
                    let tri_n = adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3);
                    (dbl_o && (sgl_o || sgl_n)) || tri_n
                }
                "S" => {
                    adj[i]
                        .iter()
                        .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                        .count()
                        >= 2
                        && adj[i].iter().any(|&(x, bi)| {
                            mol.atoms[x].element == "O"
                                && mol.bonds[bi].order == 1
                                && adj[x]
                                    .iter()
                                    .all(|&(y, _)| y == i || mol.atoms[y].element == "H")
                        })
                }
                _ => false,
            }
        });
        if has_higher_acyc {
            return None;
        }
    }
    if let Some(name) = try_name_r8b_von_baeyer_general(mol, adj, stereo, rings, arom_atoms) {
        return Some(name);
    }
    if let Some(name) = try_name_r8b_fused_general(mol, adj, stereo, rings, arom_atoms) {
        return Some(name);
    }
    if rings.len() == 1 {
        if let Some(name) = try_name_r9_mono_het_fg(mol, &rings[0], adj, stereo, arom_atoms) {
            return Some(name);
        }
        return try_name_r8b_mono_replacement_ring(mol, &rings[0], adj, stereo, arom_atoms);
    }
    // For multi-ring molecules where one specific non-aromatic ring carries the sole
    // senior FG (e.g., 1-(3,4-difluorophenyl)pyrrolidin-2-one, N-(4-bromophenyl)cyclopropane-1-carboxamide),
    // try building from that senior ring (if it's disjoint from all other rings and not a benzene).
    let site_rings: HashSet<usize> = fg_sites
        .iter()
        .filter_map(|s| rings.iter().position(|r| r.contains(&s.ring_atom)))
        .collect();
    if site_rings.len() == 1 {
        let ri = *site_rings.iter().next()?;
        let target_ring = &rings[ri];
        let trs: HashSet<usize> = target_ring.iter().copied().collect();
        let disjoint = rings
            .iter()
            .enumerate()
            .all(|(i, r)| i == ri || r.iter().all(|a| !trs.contains(a)));
        if disjoint && !target_ring.iter().all(|&a| arom_atoms[a]) {
            return try_name_r8b_mono_replacement_ring(mol, target_ring, adj, stereo, arom_atoms);
        }
    }
    None
}

fn try_parse_r8b_general(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    if let Some(m) = try_parse_r8b_von_baeyer(core)? {
        return Ok(Some(m));
    }
    if let Some(m) = try_parse_r8b_fused(core)? {
        return Ok(Some(m));
    }
    if let Some(m) = try_parse_r9_mono_het_fg(core)? {
        return Ok(Some(m));
    }
    if let Some(m) = try_parse_r9_dioxin_one(core)? {
        return Ok(Some(m));
    }
    if let Some(m) = try_parse_r8b_mono_replacement_ring(core, stereo_descs)? {
        return Ok(Some(m));
    }
    Ok(None)
}

// --- R9-3.4: Monocyclic heteroaromatic senior suffixes + 4H-1,3-dioxin-4-one ---

fn mono_het_templates() -> &'static [(&'static str, &'static str)] {
    &[
        ("1H-pyrrole", "c1cc[nH]c1"),
        ("1H-pyrazole", "c1cn[nH]c1"),
        ("1H-imidazole", "c1c[nH]cn1"),
        ("1,3-oxazole", "c1cocn1"),
        ("1,3-thiazole", "c1cscn1"),
        ("pyridine", "c1ccncc1"),
        ("pyridazine", "c1ccnnc1"),
        ("pyrimidine", "c1cncnc1"),
        ("pyrazine", "c1cnccn1"),
        ("furan", "c1ccoc1"),
        ("thiophene", "c1ccsc1"),
    ]
}

fn match_mono_het_core(
    mol: &AnalytMol,
    ring: &[usize],
    arom_atoms: &[bool],
) -> Option<(&'static str, Vec<usize>)> {
    if !ring.iter().all(|&a| arom_atoms[a]) {
        return None;
    }
    let n = ring.len();
    let n_c = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "C")
        .count();
    let n_n = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "N")
        .count();
    let n_o = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "O")
        .count();
    let n_s = ring
        .iter()
        .filter(|&&a| mol.atoms[a].element == "S")
        .count();
    let tname = match (n, n_c, n_o, n_s, n_n) {
        (5, 4, 0, 0, 1) => "1H-pyrrole",
        (5, 4, 1, 0, 0) => "furan",
        (5, 4, 0, 1, 0) => "thiophene",
        (5, 3, 0, 0, 2) => {
            let nps: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                .map(|(i, _)| i)
                .collect();
            let d = (nps[1] - nps[0]).min(5 - (nps[1] - nps[0]));
            if d == 1 {
                "1H-pyrazole"
            } else {
                "1H-imidazole"
            }
        }
        (5, 3, 1, 0, 1) => "1,3-oxazole",
        (5, 3, 0, 1, 1) => "1,3-thiazole",
        (6, 5, 0, 0, 1) => "pyridine",
        (6, 4, 0, 0, 2) => {
            let nps: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                .map(|(i, _)| i)
                .collect();
            let d = (nps[1] - nps[0]).min(6 - (nps[1] - nps[0]));
            match d {
                1 => "pyridazine",
                2 => "pyrimidine",
                _ => "pyrazine",
            }
        }
        _ => return None,
    };
    let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
        "O" => 0usize,
        "S" => 1,
        "N" if mol.total_h_count(a) >= 1 => 2,
        "N" => 3,
        _ => 9,
    };
    let ap = (0..n).min_by_key(|&i| het_prio(ring[i]))?;
    let ord: Vec<usize> = (0..n).map(|k| ring[(ap + k) % n]).collect();
    Some((tname, ord))
}

fn try_name_r9_mono_het_fg(
    mol: &AnalytMol,
    ring: &[usize],
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    arom_atoms: &[bool],
) -> Option<String> {
    let rset: HashSet<usize> = ring.iter().copied().collect();
    let (fg_kind, fg_sites) = detect_ring_fg_sites(mol, &rset, adj, stereo);
    let fk = fg_kind?;
    if !matches!(
        fk,
        RingFgKind::CarboxylicAcid
            | RingFgKind::SulfonicAcid
            | RingFgKind::Ester
            | RingFgKind::Amide
            | RingFgKind::Nitrile
            | RingFgKind::Aldehyde
            | RingFgKind::Alcohol
    ) {
        return None;
    }
    let (tname, base_ord) = match_mono_het_core(mol, ring, arom_atoms)?;
    let skip_set: HashSet<usize> = fg_sites
        .iter()
        .flat_map(|s| s.skip_atoms.iter().copied())
        .collect();
    let n = ring.len();
    let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
        "O" => 0usize,
        "S" => 1,
        "N" if mol.total_h_count(a) >= 1 => 2,
        "N" => 3,
        _ => 9,
    };
    let min_p = (0..n).map(|i| het_prio(ring[i])).min()?;
    let mut best_key: Option<(Vec<usize>, Vec<usize>, Vec<usize>)> = None;
    let mut best_name: Option<String> = None;
    let _ = base_ord;
    for start in 0..n {
        if het_prio(ring[start]) != min_p {
            continue;
        }
        for dir in [1isize, -1isize] {
            let ord: Vec<usize> = (0..n)
                .map(|k| ring[(start as isize + k as isize * dir).rem_euclid(n as isize) as usize])
                .collect();
            let mut het_locs: Vec<usize> = (0..n)
                .filter(|&i| mol.atoms[ord[i]].element != "C")
                .map(|i| i + 1)
                .collect();
            het_locs.sort_unstable();
            let mut fg_locs: Vec<usize> = fg_sites
                .iter()
                .filter_map(|s| ord.iter().position(|&a| a == s.ring_atom).map(|p| p + 1))
                .collect();
            fg_locs.sort_unstable();
            let mut all_subs: Vec<(String, String)> = Vec::new();
            let mut sub_locs: Vec<usize> = Vec::new();
            let mut ok = true;
            for (idx, &ra) in ord.iter().enumerate() {
                for &(nb, bi) in &adj[ra] {
                    if rset.contains(&nb) || skip_set.contains(&nb) || mol.atoms[nb].element == "H"
                    {
                        continue;
                    }
                    if mol.bonds[bi].order == 2 {
                        let el = mol.atoms[nb].element.as_str();
                        let term = adj[nb]
                            .iter()
                            .all(|&(y, _)| y == ra || mol.atoms[y].element == "H");
                        let sn = match (el, term) {
                            ("O", true) => Some("oxo".to_string()),
                            ("S", true) => Some("sulfanylidene".to_string()),
                            ("C", true) => Some("methylidene".to_string()),
                            _ => None,
                        };
                        if let Some(s) = sn {
                            all_subs.push(((idx + 1).to_string(), s));
                            sub_locs.push(idx + 1);
                            continue;
                        }
                        ok = false;
                        break;
                    } else if mol.bonds[bi].order != 1 {
                        ok = false;
                        break;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                        all_subs.push(((idx + 1).to_string(), sn));
                        sub_locs.push(idx + 1);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            sub_locs.sort_unstable();
            if fk == RingFgKind::Amide {
                for sn in &fg_sites[0].amide_n_subs {
                    all_subs.push(("N".to_string(), sn.clone()));
                }
            }
            let key = (het_locs, fg_locs.clone(), sub_locs);
            if best_key.as_ref().is_none_or(|b| key < *b) {
                let ester_alkyl = fg_sites.first().and_then(|s| s.ester_alkyl.as_deref());
                let name = format_ring_parent_with_fg(
                    tname,
                    Some(fk),
                    &fg_locs,
                    ester_alkyl,
                    false,
                    &all_subs,
                );
                best_key = Some(key);
                best_name = Some(name);
            }
        }
    }
    best_name
}

fn try_parse_r9_mono_het_fg(core: &str) -> Result<Option<AnalytMol>, String> {
    let (ester_opt, body) = if core.contains("carboxylate") {
        let Some((ea, rest)) = core.split_once(' ') else {
            return Ok(None);
        };
        (Some(ea), rest)
    } else {
        (None, core)
    };
    for &(tname, smi) in mono_het_templates() {
        let tl = tname.to_ascii_lowercase();
        let tl_elided = tl.strip_suffix('e').unwrap_or(&tl);
        let (pos, matched_len) = if let Some(p) = body.find(&tl) {
            (p, tl.len())
        } else if let Some(p) = body.find(tl_elided) {
            let after_e = &body[p + tl_elided.len()..];
            if after_e.starts_with('-')
                && (after_e.ends_with("ol")
                    || after_e.ends_with("one")
                    || after_e.ends_with("amine"))
            {
                (p, tl_elided.len())
            } else {
                continue;
            }
        } else {
            continue;
        };
        let prefix = body[..pos].trim_end_matches('-');
        let suffix = &body[pos + matched_len..];
        if suffix.is_empty()
            || !suffix.starts_with('-')
            || suffix.contains(')')
            || suffix.contains(']')
            || suffix.contains('}')
            || suffix.ends_with("-yl")
            || prefix.ends_with('(')
            || prefix.ends_with('[')
            || prefix.ends_with('{')
        {
            continue;
        }
        let mut mol = AnalytMol::from_smiles(smi)?;
        mol.perceive_aromaticity();
        let rings = mol.sssr_rings();
        let ring = &rings[0];
        let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
            "O" => 0usize,
            "S" => 1,
            "N" if mol.total_h_count(a) >= 1 => 2,
            "N" => 3,
            _ => 9,
        };
        let n_r = ring.len();
        let ap = (0..n_r).min_by_key(|&i| het_prio(ring[i])).unwrap_or(0);
        // Pick CW/CCW direction minimizing heteroatom locant set (e.g. pyridazine -> N at 1,2, NOT 1,6!).
        let fwd_hets: Vec<usize> = (0..n_r)
            .filter(|&k| mol.atoms[ring[(ap + k) % n_r]].element != "C")
            .collect();
        let rev_hets: Vec<usize> = (0..n_r)
            .filter(|&k| mol.atoms[ring[(ap + n_r - k) % n_r]].element != "C")
            .collect();
        let dir: isize = if rev_hets < fwd_hets { -1 } else { 1 };
        let order: Vec<usize> = (0..n_r)
            .map(|k| ring[(ap as isize + k as isize * dir).rem_euclid(n_r as isize) as usize])
            .collect();
        let (n_subs, num_subs) = split_prefix_n_and_numeric(prefix)?;
        apply_ring_suffix_to_mol(&mut mol, &order, suffix, ester_opt, &n_subs)?;
        for (loc, sub) in num_subs {
            if loc == 0 || loc > order.len() {
                return Err(format!("invalid locant {loc} for '{tname}'"));
            }
            attach_substituent(&mut mol, order[loc - 1], &sub)?;
        }
        return Ok(Some(mol));
    }
    Ok(None)
}

fn try_parse_r9_dioxin_one(core: &str) -> Result<Option<AnalytMol>, String> {
    let Some(pos) = core.find("4h-1,3-dioxin-4-one") else {
        return Ok(None);
    };
    let prefix = core[..pos].trim_end_matches('-');
    // Canonical numbering: O1-C2-O3-C4(=O)-C5=C6.
    let mut mol = AnalytMol::from_smiles("O=C1C=COCO1")?;
    let order = [mol.atoms.iter().position(|a| a.element == "O").unwrap_or(0)];
    let _ = order;
    let rings = mol.sssr_rings();
    if rings.is_empty() || rings[0].len() != 6 {
        return Err("malformed 4H-1,3-dioxin-4-one template".to_string());
    }
    let r = &rings[0];
    let o_positions: Vec<usize> = (0..6).filter(|&i| mol.atoms[r[i]].element == "O").collect();
    if o_positions.len() != 2 {
        return Err("missing O atoms in 4H-1,3-dioxin-4-one template".to_string());
    }
    let adj = mol.adjacency();
    let is_c4 = |a: usize| {
        mol.atoms[a].element == "C"
            && adj[a]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
    };
    let mut ord_opt = None;
    for &op in &o_positions {
        for dir in [1isize, -1isize] {
            let cand: Vec<usize> = (0..6)
                .map(|k| r[(op as isize + k as isize * dir).rem_euclid(6) as usize])
                .collect();
            if mol.atoms[cand[2]].element == "O" && is_c4(cand[3]) {
                ord_opt = Some(cand);
                break;
            }
        }
        if ord_opt.is_some() {
            break;
        }
    }
    let ord = ord_opt.ok_or_else(|| "cannot orient 4H-1,3-dioxin-4-one template".to_string())?;
    let (_n_subs, num_subs) = split_prefix_n_and_numeric(prefix)?;
    for (loc, sub) in num_subs {
        if loc == 0 || loc > 6 {
            return Err(format!("invalid locant {loc} for 4H-1,3-dioxin-4-one"));
        }
        attach_substituent(&mut mol, ord[loc - 1], &sub)?;
    }
    Ok(Some(mol))
}

// ---------------------------------------------------------------------------
// R10: General IUPAC 2013 Blue Book classes & mirrored round-trip parsers
// (sulfonate esters, sulfonyl chlorides, sulfonamides, unsaturated/general acyl
// chlorides, acyclic triesters, N-substituted benzamides, biaryls/heterobiaryls,
// primary/secondary/tertiary cyclic amines, and aryl hydrazines).
// Clean-room from IUPAC 2013 Blue Book P-41/P-52/P-65/P-66/P-67/P-68.
// ---------------------------------------------------------------------------

fn describe_sulfonyl_parent_r10(
    mol: &AnalytMol,
    s_idx: usize,
    r_atom: usize,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    if let Some(ring) = rings.iter().find(|r| r.len() == 6 && r.contains(&r_atom)) {
        if ring
            .iter()
            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        {
            let rset: HashSet<usize> = ring.iter().copied().collect();
            let anchor = ring.iter().position(|&a| a == r_atom)?;
            let mut subs = Vec::new();
            for (pos, &ra) in ring.iter().enumerate() {
                for &(nb, _) in &adj[ra] {
                    if rset.contains(&nb)
                        || (ra == r_atom && nb == s_idx)
                        || mol.atoms[nb].element == "H"
                    {
                        continue;
                    }
                    let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
                    subs.push((pos, sn));
                }
            }
            if subs.is_empty() {
                return Some("benzene".to_string());
            }
            let best = best_ring_numbering_from_anchor(6, anchor, &subs);
            return Some(format!("{}benzene", format_substituent_prefix(&best)));
        }
    }
    if !rings.iter().any(|r| r.contains(&r_atom)) && mol.atoms[r_atom].element == "C" {
        let (chain, unsat, subs, st_p) =
            build_rooted_acyclic_chain(mol, r_atom, s_idx, adj, stereo, rings)?;
        if !chain.is_empty() {
            return Some(format!(
                "{st_p}{}{}{unsat}e",
                format_substituent_prefix(&subs),
                alkane_stem(chain.len())
            ));
        }
    }
    None
}

fn parse_sulfonyl_parent_r10(
    parent: &str,
    attach_fn: &dyn Fn(&mut AnalytMol, usize) -> Result<(), String>,
) -> Result<Option<AnalytMol>, String> {
    let p = parent.trim();
    if let Some(pref_raw) = p.strip_suffix("benzene") {
        let mut mol = AnalytMol::from_smiles("c1ccccc1")?;
        let ring_c: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element == "C")
            .collect();
        dec_implicit_h(&mut mol, ring_c[0], 1);
        attach_fn(&mut mol, ring_c[0])?;
        let pref = pref_raw.trim_end_matches('-');
        if !pref.is_empty() {
            for (loc, sub) in parse_substituent_list(pref)? {
                if loc == 0 || loc > 6 {
                    return Err(format!("invalid benzene locant {loc} in '{parent}'"));
                }
                attach_substituent(&mut mol, ring_c[loc - 1], &sub)?;
            }
        }
        return Ok(Some(mol));
    }
    if p.ends_with("ane") || p.ends_with("ene") || p.ends_with("yne") {
        let mut mol = parse_acyclic_iupac(p)?;
        attach_fn(&mut mol, 0)?;
        return Ok(Some(mol));
    }
    Ok(None)
}

fn try_name_r10_general_classes(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    let (_, q) = element_counts_of_mol(mol);
    if q != 0 {
        return None;
    }
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let has_acid = has_carboxylic_or_sulfonic_acid(mol, adj);
    let rank = p41_senior_rank(mol, adj, rings);

    // 1. Sulfonate esters, sulfonyl chlorides, and sulfonamides (when no carboxylic/sulfonic acid).
    if !has_acid {
        let s_sites: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| {
                !rset.contains(&i)
                    && mol.atoms[i].element == "S"
                    && adj[i]
                        .iter()
                        .filter(|&&(o, bi)| mol.atoms[o].element == "O" && mol.bonds[bi].order == 2)
                        .count()
                        == 2
            })
            .collect();
        if s_sites.len() == 1 {
            let s = s_sites[0];
            let others: Vec<(usize, usize)> = adj[s]
                .iter()
                .copied()
                .filter(|&(x, bi)| {
                    !(mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                        && mol.atoms[x].element != "H"
                })
                .collect();
            if others.len() == 2 {
                // 1a. Sulfonate ester: R-S(=O)2-O-R'
                if let Some((oe, _)) = others.iter().copied().find(|&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                }) {
                    if let Some((rc, _)) = others
                        .iter()
                        .copied()
                        .find(|&(x, _)| x != oe && mol.atoms[x].element == "C")
                    {
                        if let Some(or_atom) = adj[oe]
                            .iter()
                            .map(|&(x, _)| x)
                            .find(|&x| x != s && mol.atoms[x].element != "H")
                        {
                            let r_est = describe_substituent_ex(mol, or_atom, oe, adj, stereo, 0)?;
                            let p_name = describe_sulfonyl_parent_r10(
                                mol, s, rc, adj, stereo, rings, arom_atoms,
                            )?;
                            return Some(format!(
                                "{} {p_name}sulfonate",
                                wrap_compound_sub(&r_est)
                            ));
                        }
                    }
                }
                // 1b. Sulfonyl chloride: R-S(=O)2-Cl
                if let Some((cl, _)) = others
                    .iter()
                    .copied()
                    .find(|&(x, bi)| mol.atoms[x].element == "Cl" && mol.bonds[bi].order == 1)
                {
                    if let Some((rc, _)) = others
                        .iter()
                        .copied()
                        .find(|&(x, _)| x != cl && mol.atoms[x].element == "C")
                    {
                        let p_name = describe_sulfonyl_parent_r10(
                            mol, s, rc, adj, stereo, rings, arom_atoms,
                        )?;
                        return Some(format!("{p_name}sulfonyl chloride"));
                    }
                }
                // 1c. Sulfonamide: R-S(=O)2-NR'R''
                if let Some((ni, _)) = others.iter().copied().find(|&(x, bi)| {
                    mol.atoms[x].element == "N" && mol.bonds[bi].order == 1 && !rset.contains(&x)
                }) {
                    if let Some((rc, _)) = others
                        .iter()
                        .copied()
                        .find(|&(x, _)| x != ni && mol.atoms[x].element == "C")
                    {
                        let p_name = describe_sulfonyl_parent_r10(
                            mol, s, rc, adj, stereo, rings, arom_atoms,
                        )?;
                        let mut n_subs = Vec::new();
                        for &(nb, _) in &adj[ni] {
                            if nb == s || mol.atoms[nb].element == "H" {
                                continue;
                            }
                            let sn = describe_substituent_ex(mol, nb, ni, adj, stereo, 0)?;
                            n_subs.push(("N".to_string(), sn));
                        }
                        n_subs.sort_by(|a, b| a.1.cmp(&b.1));
                        let np = format_str_loc_subs(&n_subs);
                        let sep = if !np.is_empty() && p_name.as_bytes()[0].is_ascii_digit() {
                            "-"
                        } else {
                            ""
                        };
                        return Some(format!("{np}{sep}{p_name}sulfonamide"));
                    }
                }
            }
        }
    }

    // 2. General acyclic acyl chlorides (incl. unsaturated & phenyl-substituted, e.g. cinnamoyl chloride).
    if rank == Some(4) {
        let ac_cls: Vec<(usize, usize)> = (0..mol.atoms.len())
            .filter_map(|i| {
                if rset.contains(&i) || mol.atoms[i].element != "C" {
                    return None;
                }
                let has_o = adj[i]
                    .iter()
                    .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                let cl = adj[i]
                    .iter()
                    .find(|&&(x, bi)| mol.atoms[x].element == "Cl" && mol.bonds[bi].order == 1)
                    .map(|&(x, _)| x)?;
                if has_o {
                    Some((i, cl))
                } else {
                    None
                }
            })
            .collect();
        if ac_cls.len() == 1 {
            let (co, cl) = ac_cls[0];
            if let Some(c_next) = adj[co]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != cl && !rset.contains(&x) && mol.atoms[x].element == "C")
            {
                let _ = c_next;
                if let Some((chain, unsat, subs, st_p)) =
                    build_rooted_acyclic_chain(mol, co, cl, adj, stereo, rings)
                {
                    if !chain.is_empty() {
                        if chain.len() == 2 && unsat == "an" && subs.is_empty() {
                            return Some("acetyl chloride".to_string());
                        }
                        if chain.len() == 3 && unsat == "an" && subs.is_empty() {
                            return Some("propanoyl chloride".to_string());
                        }
                        return Some(format!(
                            "{st_p}{}{}{unsat}oyl chloride",
                            format_substituent_prefix(&subs),
                            alkane_stem(chain.len())
                        ));
                    }
                }
            }
        }
    }

    // 3. Symmetric acyclic triesters (e.g. triethyl propane-1,2,3-tricarboxylate).
    if !has_acid && rank == Some(3) {
        let mut esters: Vec<(usize, usize, usize)> = Vec::new();
        for (i, a) in mol.atoms.iter().enumerate() {
            if a.element != "C" || rset.contains(&i) {
                continue;
            }
            if !adj[i]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            {
                continue;
            }
            for &(oe, bi) in &adj[i] {
                if mol.atoms[oe].element == "O"
                    && mol.bonds[bi].order == 1
                    && !rset.contains(&oe)
                    && adj[oe].len() == 2
                {
                    if let Some(cr) = adj[oe]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != i && mol.atoms[x].element == "C")
                    {
                        esters.push((i, oe, cr));
                    }
                }
            }
        }
        if esters.len() == 3 {
            let r0 = describe_substituent_ex(mol, esters[0].2, esters[0].1, adj, stereo, 0)?;
            let r1 = describe_substituent_ex(mol, esters[1].2, esters[1].1, adj, stereo, 0)?;
            let r2 = describe_substituent_ex(mol, esters[2].2, esters[2].1, adj, stereo, 0)?;
            if r0 == r1 && r1 == r2 {
                let c_atts: Vec<usize> = esters
                    .iter()
                    .filter_map(|&(co, oe, _)| {
                        adj[co]
                            .iter()
                            .map(|&(x, _)| x)
                            .find(|&x| x != oe && !rset.contains(&x) && mol.atoms[x].element == "C")
                    })
                    .collect();
                if c_atts.len() == 3 {
                    let est_cos: HashSet<usize> = esters.iter().map(|&(co, _, _)| co).collect();
                    let spine: Vec<usize> = (0..mol.atoms.len())
                        .filter(|&i| {
                            !rset.contains(&i)
                                && !est_cos.contains(&i)
                                && mol.atoms[i].element == "C"
                                && !esters.iter().any(|&(_, _, cr)| cr == i)
                                && adj[i]
                                    .iter()
                                    .any(|&(x, _)| c_atts.contains(&x) || est_cos.contains(&x))
                        })
                        .collect();
                    if spine.len() == 3 {
                        // Verify spine forms a path a-b-c and each atom carries one ester group.
                        let end_nodes: Vec<usize> = spine
                            .iter()
                            .copied()
                            .filter(|&u| {
                                adj[u].iter().filter(|&&(v, _)| spine.contains(&v)).count() == 1
                            })
                            .collect();
                        if end_nodes.len() == 2
                            && spine.iter().all(|&u| {
                                adj[u]
                                    .iter()
                                    .filter(|&&(v, _)| est_cos.contains(&v))
                                    .count()
                                    == 1
                                    && adj[u].iter().all(|&(v, _)| {
                                        spine.contains(&v)
                                            || est_cos.contains(&v)
                                            || mol.atoms[v].element == "H"
                                    })
                            })
                        {
                            let rp = if is_compound_sub(&r0) {
                                format!("tris{}", wrap_enclosing(&r0))
                            } else {
                                format!("tri{r0}")
                            };
                            let dbl_bi_opt = spine.iter().find_map(|&u| {
                                adj[u].iter().find_map(|&(v, bi)| {
                                    if spine.contains(&v) && mol.bonds[bi].order == 2 {
                                        Some(bi)
                                    } else {
                                        None
                                    }
                                })
                            });
                            if let Some(dbl_bi) = dbl_bi_opt {
                                let ez_p = match stereo.bond_ez.get(&dbl_bi) {
                                    Some('E') => "(1E)-",
                                    Some('Z') => "(1Z)-",
                                    _ => "",
                                };
                                return Some(format!("{ez_p}{rp} prop-1-ene-1,2,3-tricarboxylate"));
                            }
                            return Some(format!("{rp} propane-1,2,3-tricarboxylate"));
                        }
                    }
                }
            }
        }
    }

    // 4. General N-substituted benzamides / anilides (e.g. N-(2-methoxyphenyl)benzamide,
    //    N-benzyl-3,4-dichlorobenzamide).
    if rank == Some(5) && !rings.is_empty() {
        let mut am_list: Vec<(usize, usize, usize)> = Vec::new(); // (ring_idx, co, n_idx)
        for (ri, ring) in rings.iter().enumerate() {
            if ring.len() != 6
                || !ring
                    .iter()
                    .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
            {
                continue;
            }
            let r0: HashSet<usize> = ring.iter().copied().collect();
            for &ra in ring {
                for &(co, _) in &adj[ra] {
                    if r0.contains(&co) || mol.atoms[co].element != "C" {
                        continue;
                    }
                    let has_o = adj[co]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                    let has_sgl_o = adj[co]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1);
                    if !has_o || has_sgl_o {
                        continue;
                    }
                    if let Some(ni) = adj[co].iter().find_map(|&(x, bi)| {
                        if !rset.contains(&x)
                            && mol.atoms[x].element == "N"
                            && mol.bonds[bi].order == 1
                        {
                            Some(x)
                        } else {
                            None
                        }
                    }) {
                        am_list.push((ri, co, ni));
                    }
                }
            }
        }
        if am_list.len() == 1 {
            let (ri, co, ni) = am_list[0];
            let ring = &rings[ri];
            let r0: HashSet<usize> = ring.iter().copied().collect();
            let anchor = ring
                .iter()
                .position(|&ra| adj[ra].iter().any(|&(x, _)| x == co))?;
            let mut all_subs: Vec<(String, String)> = Vec::new();
            let mut ring_subs: Vec<(usize, String)> = Vec::new();
            let mut ok = true;
            for (pos, &ra) in ring.iter().enumerate() {
                for &(nb, _) in &adj[ra] {
                    if r0.contains(&nb) || nb == co || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                        ring_subs.push((pos, sn));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                for &(nb, _) in &adj[ni] {
                    if nb == co || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    if let Some(sn) = describe_substituent_ex(mol, nb, ni, adj, stereo, 0) {
                        all_subs.push(("N".to_string(), sn));
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && !all_subs.is_empty() {
                if !ring_subs.is_empty() {
                    let best = best_ring_numbering_from_anchor(6, anchor, &ring_subs);
                    for (loc, sn) in best {
                        all_subs.push((loc.to_string(), sn));
                    }
                }
                let pref = format_str_loc_subs(&all_subs);
                return Some(format!("{pref}benzamide"));
            }
        }
    }

    // 5. Biaryls & heterobiaryls (two disjoint aromatic rings joined by one single bond).
    if rank.is_none() && rings.len() == 2 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        let both_arom =
            rings[0].iter().all(|&a| arom_atoms[a]) && rings[1].iter().all(|&a| arom_atoms[a]);
        if r0.is_disjoint(&r1) && both_arom {
            let bridges: Vec<(usize, usize)> = rings[0]
                .iter()
                .flat_map(|&a| {
                    adj[a]
                        .iter()
                        .filter(|&&(b, bi)| r1.contains(&b) && mol.bonds[bi].order == 1)
                        .map(move |&(b, _)| (a, b))
                })
                .collect();
            if bridges.len() == 1 {
                let (a0, a1) = bridges[0];
                let het_cnt =
                    |r: &[usize]| r.iter().filter(|&&a| mol.atoms[a].element != "C").count();
                let (p_ring, s_ring, p_att, s_att) = if het_cnt(&rings[0]) > het_cnt(&rings[1]) {
                    (&rings[0], &rings[1], a0, a1)
                } else if het_cnt(&rings[1]) > het_cnt(&rings[0]) {
                    (&rings[1], &rings[0], a1, a0)
                } else {
                    (&rings[0], &rings[1], a0, a1)
                };
                let s_sub = describe_ring_substituent(mol, s_att, p_att, adj, stereo, rings, 0)?;
                // Verify all remaining exocyclic substituents belong to p_ring and can be described.
                let pr_set: HashSet<usize> = p_ring.iter().copied().collect();
                let mut subs: Vec<(usize, String)> = Vec::new();
                for (pos, &ra) in p_ring.iter().enumerate() {
                    if ra == p_att {
                        subs.push((pos, s_sub.clone()));
                    }
                    for &(nb, _) in &adj[ra] {
                        if pr_set.contains(&nb)
                            || (ra == p_att && nb == s_att)
                            || mol.atoms[nb].element == "H"
                        {
                            continue;
                        }
                        let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
                        subs.push((pos, sn));
                    }
                }
                let p_base = {
                    let els: Vec<&str> = p_ring
                        .iter()
                        .map(|&a| mol.atoms[a].element.as_str())
                        .collect();
                    let nc = els.iter().filter(|&&e| e == "C").count();
                    let nn = els.iter().filter(|&&e| e == "N").count();
                    let no = els.iter().filter(|&&e| e == "O").count();
                    let ns = els.iter().filter(|&&e| e == "S").count();
                    match (p_ring.len(), nc, nn, no, ns) {
                        (6, 6, 0, 0, 0) => Some("benzene"),
                        (6, 5, 1, 0, 0) => Some("pyridine"),
                        (5, 4, 0, 1, 0) => Some("furan"),
                        (5, 4, 0, 0, 1) => Some("thiophene"),
                        (5, 4, 1, 0, 0) => Some("1H-pyrrole"),
                        (5, 3, 2, 0, 0) => {
                            let nps: Vec<usize> = p_ring
                                .iter()
                                .enumerate()
                                .filter(|&(_, &a)| mol.atoms[a].element == "N")
                                .map(|(i, _)| i)
                                .collect();
                            let d = (nps[1] - nps[0]).min(5 - (nps[1] - nps[0]));
                            Some(if d == 1 {
                                "1H-pyrazole"
                            } else {
                                "1H-imidazole"
                            })
                        }
                        (5, 3, 1, 1, 0) => Some("1,3-oxazole"),
                        (5, 3, 1, 0, 1) => Some("1,3-thiazole"),
                        _ => None,
                    }
                }?;
                if p_base == "benzene" {
                    // Preserve retained `1,1'-biphenyl` for unsubstituted biphenyl.
                    if s_sub == "phenyl" && subs.len() == 1 {
                        return None;
                    }
                    // Symmetric 4,4'-disubstituted 1,1'-biphenyl (e.g. 4,4'-dimethyl-1,1'-biphenyl).
                    let best = best_ring_numbering_from_anchor(
                        6,
                        p_ring.iter().position(|&a| a == p_att)?,
                        &subs,
                    );
                    if best.len() == 2 && best[0].0 == 1 && best[1].0 == 4 {
                        let s0_un = best[0].1.trim_start_matches('(').trim_end_matches(')');
                        if let Some(sub_p) = s0_un
                            .strip_prefix("4-")
                            .and_then(|t| t.strip_suffix("phenyl"))
                        {
                            if sub_p == best[1].1 {
                                let mp = if is_compound_sub(sub_p) {
                                    format!("bis{}", wrap_enclosing(sub_p))
                                } else {
                                    format!("di{sub_p}")
                                };
                                return Some(format!("4,4'-{mp}-1,1'-biphenyl"));
                            }
                        }
                    }
                    let _ = s_ring;
                    return Some(format!("{}benzene", format_substituent_prefix(&best)));
                }
                let het_prio = |a: usize| match mol.atoms[a].element.as_str() {
                    "O" => 0usize,
                    "S" => 1,
                    "N" if adj[a]
                        .iter()
                        .any(|&(x, _)| !pr_set.contains(&x) && mol.atoms[x].element != "H") =>
                    {
                        2
                    }
                    "N" if mol.total_h_count(a) >= 1 => 2,
                    "N" => 3,
                    _ => 9,
                };
                let n_r = p_ring.len();
                let hp = (0..n_r)
                    .filter(|&i| het_prio(p_ring[i]) < 9)
                    .min_by_key(|&i| het_prio(p_ring[i]))?;
                type HetLocBest = (Vec<usize>, Vec<(usize, String)>);
                let mut best: Option<HetLocBest> = None;
                for dir in [1isize, -1isize] {
                    let mut hlocs: Vec<usize> = (0..n_r)
                        .filter(|&k| het_prio(p_ring[k]) < 9)
                        .map(|k| {
                            ((k as isize - hp as isize) * dir).rem_euclid(n_r as isize) as usize + 1
                        })
                        .collect();
                    hlocs.sort_unstable();
                    let mut mapped: Vec<(usize, String)> = subs
                        .iter()
                        .map(|(p, s)| {
                            (
                                ((*p as isize - hp as isize) * dir).rem_euclid(n_r as isize)
                                    as usize
                                    + 1,
                                s.clone(),
                            )
                        })
                        .collect();
                    mapped.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let take = match &best {
                        None => true,
                        Some((bh, bm)) => {
                            hlocs < *bh
                                || (hlocs == *bh
                                    && mapped.iter().map(|x| x.0).cmp(bm.iter().map(|x| x.0))
                                        == std::cmp::Ordering::Less)
                        }
                    };
                    if take {
                        best = Some((hlocs, mapped));
                    }
                }
                let (_, mapped) = best?;
                let pref = format_substituent_prefix(&mapped);
                // IUPAC 2013 P-14.7.1: retain indicated hydrogen ("1H-") on N1-substituted azoles/pyrroles.
                let emit_base = p_base;
                let sep = if !pref.is_empty() && emit_base.as_bytes()[0].is_ascii_digit() {
                    "-"
                } else {
                    ""
                };
                return Some(format!("{pref}{sep}{emit_base}"));
            }
        }
    }

    // 6. Primary / secondary / tertiary cyclic amines (e.g. cyclohexanamine, N-cyclohexylcyclohexanamine).
    if rank == Some(9) && rings.len() >= 2 {
        // Multi-ring phenol/thiol (e.g. 2-[(phenylamino)methyl]phenol): name the unique
        // phenol ring as parent so rank 9 beats acyclic/exocyclic amine (rank 11).
        let phenol_rings: Vec<&Vec<usize>> = rings
            .iter()
            .filter(|r| {
                r.len() == 6
                    && r.iter()
                        .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
                    && {
                        let rs: HashSet<usize> = r.iter().copied().collect();
                        r.iter().any(|&ra| {
                            adj[ra].iter().any(|&(nb, bi)| {
                                !rs.contains(&nb)
                                    && mol.atoms[nb].element == "O"
                                    && mol.bonds[bi].order == 1
                                    && adj[nb]
                                        .iter()
                                        .all(|&(y, _)| y == ra || mol.atoms[y].element == "H")
                            })
                        })
                    }
            })
            .collect();
        if phenol_rings.len() == 1 {
            if let Some(name) = name_mono_aromatic_ring(mol, phenol_rings[0], adj, stereo) {
                return Some(name);
            }
        }
    }
    if rank == Some(11) {
        let amines: Vec<usize> = (0..mol.atoms.len())
            .filter(|&i| {
                !rset.contains(&i)
                    && mol.atoms[i].element == "N"
                    && adj[i].iter().all(|&(x, bi)| {
                        (mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
                            || mol.atoms[x].element == "H"
                    })
            })
            .collect();
        if amines.len() == 1 {
            let n_idx = amines[0];
            let c_nbs: Vec<usize> = adj[n_idx]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| mol.atoms[x].element == "C")
                .collect();
            let ring_nbs: Vec<usize> = c_nbs
                .iter()
                .copied()
                .filter(|&c| {
                    rings.iter().any(|r| {
                        r.contains(&c)
                            && (3..=8).contains(&r.len())
                            && r.iter()
                                .all(|&a| mol.atoms[a].element == "C" && !arom_atoms[a])
                    })
                })
                .collect();
            if !ring_nbs.is_empty() {
                let anchor_c = ring_nbs[0];
                let ring = rings.iter().find(|r| r.contains(&anchor_c))?;
                let r0: HashSet<usize> = ring.iter().copied().collect();
                let mut all_subs: Vec<(String, String)> = Vec::new();
                for &other in &c_nbs {
                    if other == anchor_c {
                        continue;
                    }
                    let sn = describe_substituent_ex(mol, other, n_idx, adj, stereo, 0)?;
                    all_subs.push(("N".to_string(), sn));
                }
                let mut r_subs: Vec<(usize, String)> = Vec::new();
                let att_pos = ring.iter().position(|&a| a == anchor_c)?;
                for (pos, &ra) in ring.iter().enumerate() {
                    for &(nb, _) in &adj[ra] {
                        if r0.contains(&nb) || nb == n_idx || mol.atoms[nb].element == "H" {
                            continue;
                        }
                        let sn = describe_substituent_ex(mol, nb, ra, adj, stereo, 0)?;
                        r_subs.push((pos, sn));
                    }
                }
                if !r_subs.is_empty() {
                    let best = best_ring_numbering_from_anchor(ring.len(), att_pos, &r_subs);
                    for (loc, sn) in best {
                        all_subs.push((loc.to_string(), sn));
                    }
                }
                let pref = format_str_loc_subs(&all_subs);
                return Some(format!("{pref}cyclo{}anamine", alkane_stem(ring.len())));
            }
        }
    }

    // 7. Aryl / alkyl monosubstituted hydrazines: R-NH-NH2 -> "<R>hydrazine" (e.g. (4-methylphenyl)hydrazine).
    if rank.is_none() || rank == Some(11) {
        let nn_bonds: Vec<(usize, usize)> = mol
            .bonds
            .iter()
            .filter_map(|b| {
                if !b.aromatic
                    && b.order == 1
                    && mol.atoms[b.a].element == "N"
                    && mol.atoms[b.b].element == "N"
                    && !rset.contains(&b.a)
                    && !rset.contains(&b.b)
                {
                    let a_h = adj[b.a]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    let b_h = adj[b.b]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    if a_h == 2 && b_h == 1 {
                        Some((b.a, b.b))
                    } else if b_h == 2 && a_h == 1 {
                        Some((b.b, b.a))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        if nn_bonds.len() == 1 {
            let (n1, n2) = nn_bonds[0];
            if let Some(sub_a) = adj[n1]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != n2 && mol.atoms[x].element != "H")
            {
                let rn = describe_substituent_ex(mol, sub_a, n1, adj, stereo, 0)?;
                return Some(format!("{}hydrazine", wrap_compound_sub(&rn)));
            }
        }
    }

    None
}

fn try_parse_r10_general_classes(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    // 1a. Sulfonate ester: "<R> <parent>sulfonate" (never hijack ionic metal salts!)
    if let Some((r_part, rest)) = core.split_once(' ') {
        if !matches!(
            r_part,
            "sodium" | "potassium" | "lithium" | "calcium" | "magnesium" | "ammonium"
        ) {
            if let Some(parent) = rest.strip_suffix("sulfonate") {
                let add_est = |mol: &mut AnalytMol, att: usize| -> Result<(), String> {
                    let s = mol.add_atom(AnalytAtom::new("S"));
                    let o1 = mol.add_atom(AnalytAtom::new("O"));
                    let o2 = mol.add_atom(AnalytAtom::new("O"));
                    let oe = mol.add_atom(AnalytAtom::new("O"));
                    mol.add_bond(AnalytBond::single(att, s));
                    mol.add_bond(AnalytBond::double(s, o1));
                    mol.add_bond(AnalytBond::double(s, o2));
                    mol.add_bond(AnalytBond::single(s, oe));
                    attach_substituent(mol, oe, r_part)
                };
                if let Some(mol) = parse_sulfonyl_parent_r10(parent, &add_est)? {
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 1b. Sulfonyl chloride: "<parent>sulfonyl chloride"
    if let Some(base) = core.strip_suffix("sulfonyl chloride") {
        let add_cl = |mol: &mut AnalytMol, att: usize| -> Result<(), String> {
            let s = mol.add_atom(AnalytAtom::new("S"));
            let o1 = mol.add_atom(AnalytAtom::new("O"));
            let o2 = mol.add_atom(AnalytAtom::new("O"));
            let cl = mol.add_atom(AnalytAtom::new("Cl"));
            mol.add_bond(AnalytBond::single(att, s));
            mol.add_bond(AnalytBond::double(s, o1));
            mol.add_bond(AnalytBond::double(s, o2));
            mol.add_bond(AnalytBond::single(s, cl));
            Ok(())
        };
        if let Some(mol) = parse_sulfonyl_parent_r10(base.trim(), &add_cl)? {
            return Ok(Some(mol));
        }
    }

    // 1c. Sulfonamide: "<N-subs><parent>sulfonamide"
    // Handles N-methyl, N,N-dimethyl, N-phenyl, and ring-substituted variants (e.g. 4-methyl-N,N-dimethylbenzenesulfonamide).
    if let Some(base) = core.strip_suffix("sulfonamide") {
        if let Some(bpos) = base.rfind("benzene") {
            let before_benz = base[..bpos].trim_end_matches('-');
            let tokens = split_top_level_dashes(before_benz);
            let mut n_subs: Vec<String> = Vec::new();
            let mut ring_tokens: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < tokens.len() {
                if tokens[i] == "n" || tokens[i] == "n,n" {
                    let count = tokens[i].split(',').count();
                    if i + 1 < tokens.len() {
                        let raw = unwrap_one_enclosing(tokens[i + 1]).unwrap_or(tokens[i + 1]);
                        let sn = if count > 1 {
                            strip_sub_mult_prefix(raw)
                        } else {
                            raw
                        };
                        for _ in 0..count {
                            n_subs.push(sn.to_string());
                        }
                        i += 2;
                        continue;
                    }
                }
                ring_tokens.push(tokens[i]);
                i += 1;
            }
            let parent_joined = if ring_tokens.is_empty() {
                "benzene".to_string()
            } else {
                format!("{}-benzene", ring_tokens.join("-"))
            };
            let add_am = |mol: &mut AnalytMol, att: usize| -> Result<(), String> {
                let s = mol.add_atom(AnalytAtom::new("S"));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                let ni = mol.add_atom(AnalytAtom::new("N"));
                mol.add_bond(AnalytBond::single(att, s));
                mol.add_bond(AnalytBond::double(s, o1));
                mol.add_bond(AnalytBond::double(s, o2));
                mol.add_bond(AnalytBond::single(s, ni));
                for sn in &n_subs {
                    attach_substituent(mol, ni, sn)?;
                }
                Ok(())
            };
            if let Some(mol) = parse_sulfonyl_parent_r10(&parent_joined, &add_am)? {
                return Ok(Some(mol));
            }
        }
    }

    // 2. General acyl chloride: "<prefix><stem><unsat>oyl chloride"
    if let Some(base) = core.strip_suffix("oyl chloride") {
        let synth = format!("{base}oic acid");
        if let Ok(mut mol) = parse_acyclic_iupac(&synth) {
            if let Ok(oh) = find_acid_oh(&mol) {
                mol.atoms[oh].element = "Cl".to_string();
                mol.atoms[oh].implicit_h = Some(0);
                for (loc_opt, ch) in stereo_descs {
                    let loc = loc_opt.unwrap_or(1);
                    if loc >= 1 && loc < mol.atoms.len() {
                        if let Some(bi) = mol.bond_between(loc - 1, loc) {
                            match ch {
                                'E' | 'e' => {
                                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                                }
                                'Z' | 'z' => {
                                    mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                return Ok(Some(mol));
            }
        }
    }

    // 3. Triester: "(tri<R>|tris(<R>)) (propane|prop-1-ene)-1,2,3-tricarboxylate"
    if let Some((r_part, rest)) = core.split_once(' ') {
        if rest == "propane-1,2,3-tricarboxylate" || rest == "prop-1-ene-1,2,3-tricarboxylate" {
            let is_ene = rest == "prop-1-ene-1,2,3-tricarboxylate";
            let r_sub = if let Some(x) = r_part.strip_prefix("tris") {
                unwrap_one_enclosing(x)
            } else {
                r_part.strip_prefix("tri")
            };
            if let Some(rs) = r_sub {
                let mut mol = AnalytMol::new();
                let c0 = mol.add_atom(AnalytAtom::new("C"));
                let c1 = mol.add_atom(AnalytAtom::new("C"));
                let c2 = mol.add_atom(AnalytAtom::new("C"));
                if is_ene {
                    let bi = mol.add_bond(AnalytBond::double(c0, c1));
                    for (_, ch) in stereo_descs {
                        match ch {
                            'E' | 'e' => {
                                mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Trans;
                            }
                            'Z' | 'z' => {
                                mol.bonds[bi].stereo = crate::chem_analyt::BondStereoTag::Cis;
                            }
                            _ => {}
                        }
                    }
                } else {
                    mol.add_bond(AnalytBond::single(c0, c1));
                }
                mol.add_bond(AnalytBond::single(c1, c2));
                for c in [c0, c1, c2] {
                    let co = mol.add_atom(AnalytAtom::new("C"));
                    let od = mol.add_atom(AnalytAtom::new("O"));
                    let oe = mol.add_atom(AnalytAtom::new("O"));
                    mol.add_bond(AnalytBond::single(c, co));
                    mol.add_bond(AnalytBond::double(co, od));
                    mol.add_bond(AnalytBond::single(co, oe));
                    attach_substituent(&mut mol, oe, rs)?;
                }
                return Ok(Some(mol));
            }
        }
    }

    // 4. Primary / secondary / tertiary cyclic amines: "<subs>cyclo<stem>anamine"
    if let Some(base) = core.strip_suffix("anamine") {
        if let Some(cpos) = base.rfind("cyclo") {
            let stem = &base[cpos + 5..];
            if let Some(ring_n) = stem_to_length(stem) {
                if (3..=8).contains(&ring_n) {
                    let prefix = base[..cpos].trim_end_matches('-');
                    let mut mol = AnalytMol::new();
                    let mut ring_c = Vec::with_capacity(ring_n);
                    for _ in 0..ring_n {
                        ring_c.push(mol.add_atom(AnalytAtom::new("C")));
                    }
                    for i in 0..ring_n {
                        mol.add_bond(AnalytBond::single(ring_c[i], ring_c[(i + 1) % ring_n]));
                    }
                    let n_idx = mol.add_atom(AnalytAtom::new("N"));
                    mol.add_bond(AnalytBond::single(ring_c[0], n_idx));
                    if !prefix.is_empty() {
                        let tokens = split_top_level_dashes(prefix);
                        let mut pending: Vec<String> = Vec::new();
                        for tok in tokens {
                            let is_loc = !tok.is_empty()
                                && tok.split(',').all(|p| {
                                    p == "n"
                                        || (!p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                                });
                            if is_loc {
                                pending = tok.split(',').map(str::to_string).collect();
                                continue;
                            }
                            let sub_tok = unwrap_one_enclosing(tok).unwrap_or(tok);
                            let sub_name = strip_sub_mult_prefix(sub_tok);
                            if pending.is_empty() {
                                attach_substituent(&mut mol, ring_c[0], sub_name)?;
                            } else {
                                for l in pending.drain(..) {
                                    if l == "n" {
                                        attach_substituent(&mut mol, n_idx, sub_name)?;
                                    } else if let Ok(num) = l.parse::<usize>() {
                                        if num == 0 || num > ring_n {
                                            return Err(format!(
                                                "invalid cycloalkanamine locant {num}"
                                            ));
                                        }
                                        attach_substituent(&mut mol, ring_c[num - 1], sub_name)?;
                                    }
                                }
                            }
                        }
                    }
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 5. Monosubstituted hydrazine: "<R>hydrazine"
    if let Some(r_raw) = core.strip_suffix("hydrazine") {
        let r_clean = r_raw.trim_end_matches('-');
        if !r_clean.is_empty() && !r_clean.starts_with("1,2-") {
            let mut mol = AnalytMol::from_smiles("NN")?;
            attach_substituent(&mut mol, 0, r_clean)?;
            return Ok(Some(mol));
        }
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// R11: Additional IUPAC 2013 Blue Book general classes & mirrored parsers
// (coumarins 2H-chromen-2-one, 4-pyrones 4H-pyran-4-one, diaryl/dialkyl amines,
// N-methyl-1-phenylmethanamine, vinyl ethers, disulfides, 1,2-disubstituted
// hydrazines, 1,2-diarylethanes, dialkyl carbonates, phthalate diesters,
// acyclic tetra-esters, silyl ethers/silanes, phosphines, and phosphonates).
// ---------------------------------------------------------------------------

fn try_name_r11_general_classes(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    let (_, q) = element_counts_of_mol(mol);
    if q != 0 {
        return None;
    }
    let n = mol.atoms.len();
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let has_acid = has_carboxylic_or_sulfonic_acid(mol, adj);

    // 1. Substituted coumarins (2H-chromen-2-one): fused 6+6 benzene + 2-pyrone ring.
    if !has_acid && rings.len() == 2 && rings[0].len() == 6 && rings[1].len() == 6 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.intersection(&r1).count() == 2 {
            let (het_ring, benz_ring) = if rings[0]
                .iter()
                .filter(|&&a| mol.atoms[a].element == "O")
                .count()
                == 1
                && rings[1].iter().all(|&a| mol.atoms[a].element == "C")
            {
                (&rings[0], &rings[1])
            } else if rings[1]
                .iter()
                .filter(|&&a| mol.atoms[a].element == "O")
                .count()
                == 1
                && rings[0].iter().all(|&a| mol.atoms[a].element == "C")
            {
                (&rings[1], &rings[0])
            } else {
                (&rings[0], &rings[0])
            };
            if het_ring.as_slice() != benz_ring.as_slice() {
                let hset: HashSet<usize> = het_ring.iter().copied().collect();
                let bset: HashSet<usize> = benz_ring.iter().copied().collect();
                let o_pos = het_ring.iter().position(|&a| mol.atoms[a].element == "O")?;
                let o_atom = het_ring[o_pos];
                // Find direction O1 -> C2(=O) -> C3 -> C4 -> C4a(BH) -> C8a(BH).
                for dir in [1isize, -1isize] {
                    let h_ord: Vec<usize> = (0..6)
                        .map(|k| {
                            het_ring[(o_pos as isize + k as isize * dir).rem_euclid(6) as usize]
                        })
                        .collect();
                    let c2 = h_ord[1];
                    let is_co = adj[c2].iter().any(|&(x, bi)| {
                        !hset.contains(&x)
                            && !bset.contains(&x)
                            && mol.atoms[x].element == "O"
                            && mol.bonds[bi].order == 2
                    });
                    if is_co && bset.contains(&h_ord[4]) && bset.contains(&h_ord[5]) {
                        let c4a = h_ord[4];
                        let c8a = h_ord[5];
                        // Walk benz_ring starting at c4a away from c8a -> C5, C6, C7, C8.
                        let c4a_pos = benz_ring.iter().position(|&a| a == c4a)?;
                        let bdir = if benz_ring[(c4a_pos + 1) % 6] != c8a {
                            1isize
                        } else {
                            -1isize
                        };
                        let b_ord: Vec<usize> = (0..6)
                            .map(|k| {
                                benz_ring
                                    [(c4a_pos as isize + k as isize * bdir).rem_euclid(6) as usize]
                            })
                            .collect();
                        // Canonical numbering: 1=O, 2=C2(=O), 3=C3, 4=C4, 5=C5, 6=C6, 7=C7, 8=C8
                        let sites = [
                            (3usize, h_ord[2]),
                            (4, h_ord[3]),
                            (5, b_ord[1]),
                            (6, b_ord[2]),
                            (7, b_ord[3]),
                            (8, b_ord[4]),
                        ];
                        let mut subs: Vec<(usize, String)> = Vec::new();
                        let mut ok = true;
                        for (loc, ra) in sites {
                            for &(nb, _) in &adj[ra] {
                                if hset.contains(&nb)
                                    || bset.contains(&nb)
                                    || mol.atoms[nb].element == "H"
                                {
                                    continue;
                                }
                                if let Some(sn) =
                                    describe_substituent_ex(mol, nb, ra, adj, stereo, 0)
                                {
                                    subs.push((loc, sn));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if ok && adj[o_atom].len() == 2 {
                            return Some(format!(
                                "{}2H-chromen-2-one",
                                if subs.is_empty() {
                                    String::new()
                                } else {
                                    format!("{}-", format_substituent_prefix(&subs))
                                }
                            ));
                        }
                    }
                }
            }
        }
    }

    // 2. Substituted 4-pyrones (4H-pyran-4-one): 6-ring with 1 O, 5 C, and C4(=O).
    if !has_acid && rings.len() == 1 && rings[0].len() == 6 {
        let ring = &rings[0];
        let r0: HashSet<usize> = ring.iter().copied().collect();
        let no = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "O")
            .count();
        let nc = ring
            .iter()
            .filter(|&&a| mol.atoms[a].element == "C")
            .count();
        if no == 1 && nc == 5 {
            let o_pos = ring.iter().position(|&a| mol.atoms[a].element == "O")?;
            let c4_atom = ring[(o_pos + 3) % 6];
            let has_c4_co = adj[c4_atom].iter().any(|&(x, bi)| {
                !r0.contains(&x) && mol.atoms[x].element == "O" && mol.bonds[bi].order == 2
            });
            let c2c3_ok = adj[ring[(o_pos + 1) % 6]]
                .iter()
                .any(|&(x, _)| x == ring[(o_pos + 2) % 6]);
            if has_c4_co && c2c3_ok {
                let mut best: Option<Vec<(usize, String)>> = None;
                let mut ok = true;
                for dir in [1isize, -1isize] {
                    let mut subs: Vec<(usize, String)> = Vec::new();
                    for k in [1usize, 2, 4, 5] {
                        let ra = ring[(o_pos as isize + k as isize * dir).rem_euclid(6) as usize];
                        for &(nb, _) in &adj[ra] {
                            if r0.contains(&nb) || mol.atoms[nb].element == "H" {
                                continue;
                            }
                            if let Some(sn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                                subs.push((k + 1, sn));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    subs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    if best.as_ref().is_none_or(|b| {
                        subs.iter().map(|x| x.0).cmp(b.iter().map(|x| x.0))
                            == std::cmp::Ordering::Less
                    }) {
                        best = Some(subs);
                    }
                }
                if ok {
                    let pref = format_substituent_prefix(&best.unwrap_or_default());
                    return Some(if pref.is_empty() {
                        "4H-pyran-4-one".to_string()
                    } else {
                        format!("{pref}-4H-pyran-4-one")
                    });
                }
            }
        }
    }

    // 3. Dialkyl carbonates: R-O-C(=O)-O-R' (symmetric) -> "di<R> carbonate".
    if !has_acid && rings.is_empty() {
        for (i, a) in mol.atoms.iter().enumerate() {
            if a.element != "C" {
                continue;
            }
            let o_dbl = adj[i]
                .iter()
                .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                .count();
            let o_est: Vec<usize> = adj[i]
                .iter()
                .filter(|&&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                })
                .map(|&(x, _)| x)
                .collect();
            if o_dbl == 1 && o_est.len() == 2 && adj[i].len() == 3 {
                let r0_a = adj[o_est[0]].iter().map(|&(x, _)| x).find(|&x| x != i)?;
                let r1_a = adj[o_est[1]].iter().map(|&(x, _)| x).find(|&x| x != i)?;
                let n0 = describe_substituent_ex(mol, r0_a, o_est[0], adj, stereo, 0)?;
                let n1 = describe_substituent_ex(mol, r1_a, o_est[1], adj, stereo, 0)?;
                if n0 == n1 {
                    let rp = if is_compound_sub(&n0) {
                        format!("bis{}", wrap_enclosing(&n0))
                    } else {
                        format!("di{n0}")
                    };
                    return Some(format!("{rp} carbonate"));
                }
            }
        }
    }

    // 4. Symmetric dicarboxylate diesters on benzene or saturated carbocycle (3..=8).
    if !has_acid && rings.len() == 1 && (3..=8).contains(&rings[0].len()) {
        let ring = &rings[0];
        let r0: HashSet<usize> = ring.iter().copied().collect();
        let is_benz = ring.len() == 6
            && ring
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a]);
        let is_sat_carbo = ring.iter().all(|&a| mol.atoms[a].element == "C")
            && (0..ring.len()).all(|i| {
                mol.bond_between(ring[i], ring[(i + 1) % ring.len()])
                    .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
            });
        if is_benz || is_sat_carbo {
            let mut ests: Vec<(usize, usize, usize, usize)> = Vec::new(); // (pos, co, oe, cr)
            for (pos, &ra) in ring.iter().enumerate() {
                for &(co, _) in &adj[ra] {
                    if r0.contains(&co) || mol.atoms[co].element != "C" {
                        continue;
                    }
                    let has_d = adj[co]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2);
                    if let Some(&(oe, _)) = adj[co].iter().find(|&&(x, bi)| {
                        mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                    }) {
                        if has_d {
                            if let Some(cr) = adj[oe]
                                .iter()
                                .map(|&(x, _)| x)
                                .find(|&x| x != co && mol.atoms[x].element == "C")
                            {
                                ests.push((pos, co, oe, cr));
                            }
                        }
                    }
                }
            }
            if ests.len() == 2 {
                let r_a = describe_substituent_ex(mol, ests[0].3, ests[0].2, adj, stereo, 0)?;
                let r_b = describe_substituent_ex(mol, ests[1].3, ests[1].2, adj, stereo, 0)?;
                let only_two = ring.iter().all(|&ra| {
                    adj[ra].iter().all(|&(x, _)| {
                        r0.contains(&x)
                            || ests.iter().any(|&(_, co, _, _)| co == x)
                            || mol.atoms[x].element == "H"
                    })
                });
                if r_a == r_b && only_two {
                    let rn = ring.len();
                    let d = (ests[1].0 as isize - ests[0].0 as isize).unsigned_abs();
                    let loc2 = d.min(rn - d) + 1;
                    let rp = if is_compound_sub(&r_a) {
                        format!("bis{}", wrap_enclosing(&r_a))
                    } else {
                        format!("di{r_a}")
                    };
                    let parent = if is_benz {
                        "benzene".to_string()
                    } else {
                        format!("cyclo{}ane", alkane_stem(rn))
                    };
                    return Some(format!("{rp} {parent}-1,{loc2}-dicarboxylate"));
                }
            }
        }
    }

    // 5. Symmetric acyclic tetra-esters: R4(OOC)4 on ethane (e.g. tetraethyl ethane-1,1,2,2-tetracarboxylate).
    if !has_acid && rings.is_empty() {
        let mut esters: Vec<(usize, usize, usize)> = Vec::new();
        for (i, a) in mol.atoms.iter().enumerate() {
            if a.element != "C" {
                continue;
            }
            if !adj[i]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            {
                continue;
            }
            for &(oe, bi) in &adj[i] {
                if mol.atoms[oe].element == "O" && mol.bonds[bi].order == 1 && adj[oe].len() == 2 {
                    if let Some(cr) = adj[oe]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != i && mol.atoms[x].element == "C")
                    {
                        esters.push((i, oe, cr));
                    }
                }
            }
        }
        if esters.len() == 4 {
            let rnames: Option<Vec<String>> = esters
                .iter()
                .map(|&(_, oe, cr)| describe_substituent_ex(mol, cr, oe, adj, stereo, 0))
                .collect();
            if let Some(rns) = rnames {
                if rns.iter().all(|s| s == &rns[0]) {
                    let est_cos: HashSet<usize> = esters.iter().map(|&(co, _, _)| co).collect();
                    let spine: Vec<usize> = (0..n)
                        .filter(|&i| {
                            mol.atoms[i].element == "C"
                                && !est_cos.contains(&i)
                                && adj[i]
                                    .iter()
                                    .filter(|&&(x, _)| est_cos.contains(&x))
                                    .count()
                                    >= 1
                        })
                        .collect();
                    if spine.len() == 2 && mol.bond_between(spine[0], spine[1]).is_some() {
                        let c0 = adj[spine[0]]
                            .iter()
                            .filter(|&&(x, _)| est_cos.contains(&x))
                            .count();
                        let c1 = adj[spine[1]]
                            .iter()
                            .filter(|&&(x, _)| est_cos.contains(&x))
                            .count();
                        if c0 == 2 && c1 == 2 {
                            return Some(format!(
                                "tetra{} ethane-1,1,2,2-tetracarboxylate",
                                rns[0]
                            ));
                        }
                    }
                }
            }
        }
    }

    // 6. Phosphines (PAr3) & dialkyl alkylphosphonates (R'P(=O)(OR)2).
    let p_sites: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "P").collect();
    if !has_acid && p_sites.len() == 1 {
        let p = p_sites[0];
        let p_nbs: Vec<(usize, usize)> = adj[p]
            .iter()
            .copied()
            .filter(|&(x, _)| mol.atoms[x].element != "H")
            .collect();
        // 6a. Triaryl / trialkyl phosphane: P(R)3
        if p_nbs.len() == 3
            && p_nbs
                .iter()
                .all(|&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
        {
            let rns: Option<Vec<String>> = p_nbs
                .iter()
                .map(|&(x, _)| describe_substituent_ex(mol, x, p, adj, stereo, 0))
                .collect();
            if let Some(rns) = rns {
                if rns.iter().all(|s| s == &rns[0]) {
                    return Some(format!("tri{}phosphane", rns[0]));
                }
            }
        }
        // 6b. Dialkyl alkylphosphonate: R'-P(=O)(OR)2
        let po_dbl = p_nbs
            .iter()
            .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            .count();
        let po_est: Vec<usize> = p_nbs
            .iter()
            .filter(|&&(x, bi)| {
                mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
            })
            .map(|&(x, _)| x)
            .collect();
        let p_c: Vec<usize> = p_nbs
            .iter()
            .filter(|&&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
            .map(|&(x, _)| x)
            .collect();
        if po_dbl == 1 && po_est.len() == 2 && p_c.len() == 1 {
            let r0 = adj[po_est[0]].iter().map(|&(x, _)| x).find(|&x| x != p)?;
            let r1 = adj[po_est[1]].iter().map(|&(x, _)| x).find(|&x| x != p)?;
            let rn0 = describe_substituent_ex(mol, r0, po_est[0], adj, stereo, 0)?;
            let rn1 = describe_substituent_ex(mol, r1, po_est[1], adj, stereo, 0)?;
            let rp = describe_substituent_ex(mol, p_c[0], p, adj, stereo, 0)?;
            if rn0 == rn1 {
                return Some(format!("di{rn0} {rp}phosphonate"));
            }
        }
    }

    // 7. Silyl ethers: R3Si-O-R' -> "trimethyl(<R'>oxy)silane".
    let si_sites: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "Si").collect();
    if !has_acid && si_sites.len() == 1 {
        let si = si_sites[0];
        let snbs: Vec<usize> = adj[si]
            .iter()
            .map(|&(x, _)| x)
            .filter(|&x| mol.atoms[x].element != "H")
            .collect();
        if snbs.len() == 4 {
            let me_cnt = snbs
                .iter()
                .filter(|&&x| mol.atoms[x].element == "C" && adj[x].len() == 1)
                .count();
            let o_opt = snbs
                .iter()
                .copied()
                .find(|&x| mol.atoms[x].element == "O" && adj[x].len() == 2);
            if me_cnt == 3 {
                if let Some(o) = o_opt {
                    let osub = describe_substituent_ex(mol, o, si, adj, stereo, 0)?;
                    return Some(format!("trimethyl({osub})silane"));
                }
            }
        }
    }

    // 8. Disulfides: R-S-S-R' -> "(<short>yldisulfanyl)<long>ane".
    if !has_acid
        && rings.is_empty()
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "S" | "H"))
    {
        let s_sites: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "S").collect();
        if s_sites.len() == 2
            && mol
                .bond_between(s_sites[0], s_sites[1])
                .is_some_and(|bi| mol.bonds[bi].order == 1)
        {
            let (s0, s1) = (s_sites[0], s_sites[1]);
            let s0_hdeg = adj[s0]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element != "H")
                .count();
            let s1_hdeg = adj[s1]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element != "H")
                .count();
            if s0_hdeg == 2 && s1_hdeg == 2 {
                let c0 = adj[s0]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != s1 && mol.atoms[x].element == "C")?;
                let c1 = adj[s1]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != s0 && mol.atoms[x].element == "C")?;
                if let (Some(l0), Some(l1)) = (
                    count_simple_chain(mol, c0, s0, adj),
                    count_simple_chain(mol, c1, s1, adj),
                ) {
                    if l0 == l1 {
                        return Some(format!("1,2-di{}yldisulfane", alkane_stem(l0)));
                    }
                    let (short, long) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
                    return Some(format!(
                        "({}yldisulfanyl){}ane",
                        alkane_stem(short),
                        alkane_stem(long)
                    ));
                }
                if let (Some(n0), Some(n1)) = (
                    describe_substituent_ex(mol, c0, s0, adj, stereo, 0),
                    describe_substituent_ex(mol, c1, s1, adj, stereo, 0),
                ) {
                    if n0 == n1 {
                        let mp = if is_compound_sub(&n0) || n0.contains('-') {
                            format!("1,2-bis{}", wrap_enclosing(&n0))
                        } else {
                            format!("1,2-di{n0}")
                        };
                        return Some(format!("{mp}disulfane"));
                    }
                    let (a, b) = if sub_alpha_key(&n0) <= sub_alpha_key(&n1) {
                        (&n0, &n1)
                    } else {
                        (&n1, &n0)
                    };
                    return Some(format!(
                        "1-{}-2-{}disulfane",
                        wrap_compound_sub(a),
                        wrap_compound_sub(b)
                    ));
                }
            }
        }
    }

    // 9. Vinyl ethers: R-O-CH=CH2 -> "<R>oxyethene".
    if !has_acid
        && rings.is_empty()
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "O" | "H"))
    {
        let os: Vec<usize> = (0..n)
            .filter(|&i| mol.atoms[i].element == "O" && adj[i].len() == 2)
            .collect();
        if os.len() == 1 {
            let o = os[0];
            let (a0, a1) = (adj[o][0].0, adj[o][1].0);
            for (vin, alk) in [(a0, a1), (a1, a0)] {
                let is_vin = mol.atoms[vin].element == "C"
                    && adj[vin].len() == 2
                    && adj[vin].iter().any(|&(c2, bi)| {
                        c2 != o
                            && mol.atoms[c2].element == "C"
                            && mol.bonds[bi].order == 2
                            && adj[c2].len() == 1
                    });
                if is_vin {
                    if let Some(l) = count_simple_chain(mol, alk, o, adj) {
                        return Some(format!("{}oxyethene", alkane_stem(l)));
                    }
                }
            }
        }
    }

    // 10. 1,2-Disubstituted hydrazines: R-NH-NH-R' (e.g. 1,2-diphenylhydrazine).
    let rank = p41_senior_rank(mol, adj, rings);
    if !has_acid && (rank.is_none() || rank == Some(11)) {
        let nn_bonds: Vec<(usize, usize)> = mol
            .bonds
            .iter()
            .filter_map(|b| {
                if !b.aromatic
                    && b.order == 1
                    && mol.atoms[b.a].element == "N"
                    && mol.atoms[b.b].element == "N"
                    && !rset.contains(&b.a)
                    && !rset.contains(&b.b)
                {
                    let ah = adj[b.a]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    let bh = adj[b.b]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    if ah == 2 && bh == 2 {
                        Some((b.a, b.b))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        if nn_bonds.len() == 1 {
            let (n1, n2) = nn_bonds[0];
            let s1 = adj[n1]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != n2 && mol.atoms[x].element != "H")?;
            let s2 = adj[n2]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != n1 && mol.atoms[x].element != "H")?;
            let rn1 = describe_substituent_ex(mol, s1, n1, adj, stereo, 0)?;
            let rn2 = describe_substituent_ex(mol, s2, n2, adj, stereo, 0)?;
            if rn1 == rn2 {
                let mp = if is_compound_sub(&rn1) {
                    format!("1,2-bis{}", wrap_enclosing(&rn1))
                } else {
                    format!("1,2-di{rn1}")
                };
                return Some(format!("{mp}hydrazine"));
            }
        }
    }

    // 11. Diaryl amines (e.g. N-phenylaniline, 4-nitroso-N-phenylaniline) & secondary dialkyl amines
    //     (e.g. N-(propan-2-yl)propan-2-amine) & N-methyl-1-phenylmethanamine.
    if !has_acid && rank == Some(11) {
        let amines: Vec<usize> = (0..n)
            .filter(|&i| {
                !rset.contains(&i)
                    && mol.atoms[i].element == "N"
                    && adj[i].iter().all(|&(x, bi)| {
                        (mol.atoms[x].element == "C" && mol.bonds[bi].order == 1)
                            || mol.atoms[x].element == "H"
                    })
            })
            .collect();
        if amines.len() == 1 {
            let ni = amines[0];
            let c_nbs: Vec<usize> = adj[ni]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| mol.atoms[x].element == "C")
                .collect();
            // 11a. Diaryl amine: Ar-NH-Ar'
            if rings.len() == 2
                && c_nbs.len() == 2
                && c_nbs.iter().all(|&c| rset.contains(&c) && arom_atoms[c])
            {
                let mut best: Option<(usize, String)> = None;
                for (parent_c, sub_c) in [(c_nbs[0], c_nbs[1]), (c_nbs[1], c_nbs[0])] {
                    let ring = rings.iter().find(|r| r.contains(&parent_c))?;
                    if ring.len() != 6
                        || !ring
                            .iter()
                            .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
                    {
                        continue;
                    }
                    let pr_set: HashSet<usize> = ring.iter().copied().collect();
                    let anchor = ring.iter().position(|&a| a == parent_c)?;
                    let mut all_subs: Vec<(String, String)> = Vec::new();
                    let sn = describe_ring_substituent(mol, sub_c, ni, adj, stereo, rings, 0)?;
                    all_subs.push(("N".to_string(), sn));
                    let mut r_subs: Vec<(usize, String)> = Vec::new();
                    let mut ok = true;
                    for (pos, &ra) in ring.iter().enumerate() {
                        for &(nb, _) in &adj[ra] {
                            if pr_set.contains(&nb) || nb == ni || mol.atoms[nb].element == "H" {
                                continue;
                            }
                            if let Some(rn) = describe_substituent_ex(mol, nb, ra, adj, stereo, 0) {
                                r_subs.push((pos, rn));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok {
                        let score = r_subs.len();
                        if !r_subs.is_empty() {
                            let best_r = best_ring_numbering_from_anchor(6, anchor, &r_subs);
                            for (loc, rn) in best_r {
                                all_subs.push((loc.to_string(), rn));
                            }
                        }
                        let cand = format!("{}aniline", format_str_loc_subs(&all_subs));
                        if best.as_ref().is_none_or(|(bs, _)| score > *bs) {
                            best = Some((score, cand));
                        }
                    }
                }
                if let Some((_, name)) = best {
                    return Some(name);
                }
            }
            // 11b. Secondary symmetrical diisopropyl amine -> N-(propan-2-yl)propan-2-amine.
            if rings.is_empty() && c_nbs.len() == 2 {
                let is_ipr = |c: usize| {
                    adj[c]
                        .iter()
                        .filter(|&&(x, _)| {
                            x != ni && mol.atoms[x].element == "C" && adj[x].len() == 1
                        })
                        .count()
                        == 2
                        && adj[c].len() == 3
                };
                if is_ipr(c_nbs[0]) && is_ipr(c_nbs[1]) {
                    return Some("N-(propan-2-yl)propan-2-amine".to_string());
                }
            }
            // 11c. N-methyl-1-phenylmethanamine (general N-alkyl-1-arylmethanamine).
            if rings.len() == 1 && rings[0].len() == 6 && c_nbs.len() == 2 {
                let r0: HashSet<usize> = rings[0].iter().copied().collect();
                if rings[0]
                    .iter()
                    .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
                {
                    for (bn, alk) in [(c_nbs[0], c_nbs[1]), (c_nbs[1], c_nbs[0])] {
                        let is_benzyl_c = !r0.contains(&bn)
                            && adj[bn].len() == 2
                            && adj[bn].iter().any(|&(x, _)| r0.contains(&x));
                        if is_benzyl_c {
                            if let Some(l) = count_simple_chain(mol, alk, ni, adj) {
                                let aryl =
                                    adj[bn].iter().map(|&(x, _)| x).find(|&x| r0.contains(&x))?;
                                let ar_name = describe_ring_substituent(
                                    mol, aryl, bn, adj, stereo, rings, 0,
                                )?;
                                return Some(format!(
                                    "N-{}yl-1-{}methanamine",
                                    alkane_stem(l),
                                    wrap_compound_sub(&ar_name)
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 12. 1,2-Diarylethanes: Ar-CH2-CH2-Ar' (e.g. 1,2-diphenylethane).
    if !has_acid && rank.is_none() && rings.len() == 2 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1)
            && rings[0].len() == 6
            && rings[1].len() == 6
            && rings[0]
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
            && rings[1]
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        {
            let acyc_c: Vec<usize> = (0..n)
                .filter(|&i| !r0.contains(&i) && !r1.contains(&i) && mol.atoms[i].element == "C")
                .collect();
            if acyc_c.len() == 2
                && mol
                    .bond_between(acyc_c[0], acyc_c[1])
                    .is_some_and(|bi| mol.bonds[bi].order == 1)
                && adj[acyc_c[0]].len() == 2
                && adj[acyc_c[1]].len() == 2
            {
                let (c0, c1) = (acyc_c[0], acyc_c[1]);
                let a0 = adj[c0].iter().map(|&(x, _)| x).find(|&x| x != c1)?;
                let a1 = adj[c1].iter().map(|&(x, _)| x).find(|&x| x != c0)?;
                if (r0.contains(&a0) && r1.contains(&a1)) || (r1.contains(&a0) && r0.contains(&a1))
                {
                    let s0 = describe_ring_substituent(mol, a0, c0, adj, stereo, rings, 0)?;
                    let s1 = describe_ring_substituent(mol, a1, c1, adj, stereo, rings, 0)?;
                    if s0 == s1 {
                        let mp = if is_compound_sub(&s0) {
                            format!("1,2-bis{}", wrap_enclosing(&s0))
                        } else {
                            format!("1,2-di{s0}")
                        };
                        return Some(format!("{mp}ethane"));
                    }
                    let mut pair = [s0, s1];
                    pair.sort();
                    return Some(format!(
                        "1-{}-2-{}ethane",
                        wrap_compound_sub(&pair[0]),
                        wrap_compound_sub(&pair[1])
                    ));
                }
            }
        }
    }

    // 13. Central benzene ring bearing >= 2 alkoxy/aryloxy substituents (e.g. 1,4-bis(benzyloxy)benzene).
    if !has_acid && rank.is_none() && rings.len() >= 2 {
        let benz_rings: Vec<&Vec<usize>> = rings
            .iter()
            .filter(|r| {
                if r.len() != 6
                    || !r
                        .iter()
                        .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
                {
                    return false;
                }
                let br: HashSet<usize> = r.iter().copied().collect();
                let o_subs = r
                    .iter()
                    .flat_map(|&a| adj[a].iter().map(|&(nb, _)| nb))
                    .filter(|&nb| !br.contains(&nb) && mol.atoms[nb].element == "O")
                    .count();
                o_subs >= 2
            })
            .collect();
        if benz_rings.len() == 1 {
            if let Some(nm) = name_mono_aromatic_ring(mol, benz_rings[0], adj, stereo) {
                return Some(nm);
            }
        }
        // 14. Unique disjoint monocyclic heteroaromatic ring (e.g. 2,5-diphenylfuran,
        //     2,5-bis(4-bromophenyl)-3,6-dimethylpyrazine).
        let het_rings: Vec<&Vec<usize>> = rings
            .iter()
            .enumerate()
            .filter(|&(ri, r)| {
                let rs: HashSet<usize> = r.iter().copied().collect();
                let disjoint = rings
                    .iter()
                    .enumerate()
                    .all(|(j, r2)| j == ri || r2.iter().all(|a| !rs.contains(a)));
                disjoint && match_mono_het_core(mol, r, arom_atoms).is_some()
            })
            .map(|(_, r)| r)
            .collect();
        if het_rings.len() == 1 {
            if let Some(nm) = name_mono_aromatic_ring(mol, het_rings[0], adj, stereo) {
                return Some(nm);
            }
        }
    }
    // 15. Unique disjoint benzene ring bearing a senior aldehyde/nitrile
    //     when other rings are purely aryl/heteroaryl substituents (e.g. 4-(phenylsulfanylmethyl)benzaldehyde).
    if !has_acid && matches!(rank, Some(6 | 7)) && rings.len() >= 2 {
        let senior_benz: Vec<&Vec<usize>> = rings
            .iter()
            .enumerate()
            .filter(|&(ri, r)| {
                if r.len() != 6
                    || !r
                        .iter()
                        .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
                {
                    return false;
                }
                let rs: HashSet<usize> = r.iter().copied().collect();
                let disjoint = rings
                    .iter()
                    .enumerate()
                    .all(|(j, r2)| j == ri || r2.iter().all(|a| !rs.contains(a)));
                if !disjoint {
                    return false;
                }
                r.iter().any(|&a| {
                    adj[a].iter().any(|&(nb, _)| {
                        !rs.contains(&nb)
                            && mol.atoms[nb].element == "C"
                            && (adj[nb].iter().any(|&(x, bi)| {
                                mol.atoms[x].element == "O"
                                    && mol.bonds[bi].order == 2
                                    && mol.total_h_count(nb) >= 1
                            }) || adj[nb].iter().any(|&(x, bi)| {
                                mol.atoms[x].element == "N" && mol.bonds[bi].order == 3
                            }))
                    })
                })
            })
            .map(|(_, r)| r)
            .collect();
        if senior_benz.len() == 1 {
            if let Some(nm) = name_mono_aromatic_ring(mol, senior_benz[0], adj, stereo) {
                return Some(nm);
            }
        }
    }

    None
}

fn try_parse_r11_general_classes(
    core: &str,
    _stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    // 1. Substituted coumarins: "<prefix>2H-chromen-2-one"
    if let Some(pref_raw) = core.strip_suffix("2h-chromen-2-one") {
        let mut mol = AnalytMol::from_smiles("O=c1ccc2ccccc2o1")?;
        // Atom order in O=c1ccc2ccccc2o1: 0=O, 1=C2, 2=C3, 3=C4, 4=C4a, 5=C5, 6=C6, 7=C7, 8=C8, 9=C8a, 10=O1.
        let loc_atom = |loc: usize| match loc {
            3 => Some(2usize),
            4 => Some(3),
            5 => Some(5),
            6 => Some(6),
            7 => Some(7),
            8 => Some(8),
            _ => None,
        };
        let pref = pref_raw.trim_end_matches('-');
        if !pref.is_empty() {
            for (loc, sub) in parse_substituent_list(pref)? {
                let att = loc_atom(loc).ok_or_else(|| format!("invalid coumarin locant {loc}"))?;
                attach_substituent(&mut mol, att, &sub)?;
            }
        }
        return Ok(Some(mol));
    }

    // 2. Substituted 4-pyrones: "<prefix>4H-pyran-4-one"
    if let Some(pref_raw) = core.strip_suffix("4h-pyran-4-one") {
        let mut mol = AnalytMol::from_smiles("O=c1ccocc1")?;
        // Atom order in O=c1ccocc1: 0=O, 1=C4, 2=C3, 3=C2, 4=O1, 5=C6, 6=C5.
        let loc_atom = |loc: usize| match loc {
            2 => Some(3usize),
            3 => Some(2),
            5 => Some(6),
            6 => Some(5),
            _ => None,
        };
        let pref = pref_raw.trim_end_matches('-');
        if !pref.is_empty() {
            for (loc, sub) in parse_substituent_list(pref)? {
                let att = loc_atom(loc).ok_or_else(|| format!("invalid 4-pyrone locant {loc}"))?;
                attach_substituent(&mut mol, att, &sub)?;
            }
        }
        return Ok(Some(mol));
    }

    // 3. Dialkyl carbonate: "(di<R>|bis(<R>)) carbonate"
    if let Some(r_part) = core.strip_suffix(" carbonate") {
        let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
            unwrap_one_enclosing(x)
        } else {
            r_part.strip_prefix("di")
        };
        if let Some(rs) = r_sub {
            let mut mol = AnalytMol::from_smiles("O=C(O)O")?;
            let adj = mol.adjacency();
            let o_sgl: Vec<usize> = adj[1]
                .iter()
                .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 1)
                .map(|&(x, _)| x)
                .collect();
            if o_sgl.len() == 2 {
                attach_substituent(&mut mol, o_sgl[0], rs)?;
                attach_substituent(&mut mol, o_sgl[1], rs)?;
                return Ok(Some(mol));
            }
        }
    }

    // 4. Symmetric dicarboxylate diester: "di<R> (benzene|cyclo<stem>ane)-1,<loc>-dicarboxylate"
    if let Some((r_part, rest)) = core.split_once(' ') {
        if let Some(before_dico) = rest.strip_suffix("-dicarboxylate") {
            if let Some((parent, loc_s)) = before_dico.rsplit_once("-1,") {
                if let Ok(loc2) = loc_s.parse::<usize>() {
                    let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
                        unwrap_one_enclosing(x)
                    } else {
                        r_part.strip_prefix("di")
                    };
                    if let Some(rs) = r_sub {
                        let ring_mol_opt: Option<AnalytMol> = if parent == "benzene"
                            && (2..=4).contains(&loc2)
                        {
                            AnalytMol::from_smiles("c1ccccc1").ok()
                        } else if let Some(st) = parent
                            .strip_prefix("cyclo")
                            .and_then(|s| s.strip_suffix("ane"))
                        {
                            if let Some(rn) = stem_to_length(st) {
                                if (3..=8).contains(&rn) && loc2 >= 2 && loc2 <= rn {
                                    let mut m = AnalytMol::new();
                                    let ids: Vec<usize> =
                                        (0..rn).map(|_| m.add_atom(AnalytAtom::new("C"))).collect();
                                    for i in 0..rn {
                                        m.add_bond(AnalytBond::single(ids[i], ids[(i + 1) % rn]));
                                    }
                                    Some(m)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(mut mol) = ring_mol_opt {
                            for idx in [0usize, loc2 - 1] {
                                dec_implicit_h(&mut mol, idx, 1);
                                let c = mol.add_atom(AnalytAtom::new("C"));
                                let od = mol.add_atom(AnalytAtom::new("O"));
                                let oe = mol.add_atom(AnalytAtom::new("O"));
                                mol.add_bond(AnalytBond::single(idx, c));
                                mol.add_bond(AnalytBond::double(c, od));
                                mol.add_bond(AnalytBond::single(c, oe));
                                attach_substituent(&mut mol, oe, rs)?;
                            }
                            return Ok(Some(mol));
                        }
                    }
                }
            }
        }
    }

    // 5. Tetra-ester: "tetra<R> ethane-1,1,2,2-tetracarboxylate"
    if let Some(r_part) = core.strip_suffix(" ethane-1,1,2,2-tetracarboxylate") {
        if let Some(rs) = r_part.strip_prefix("tetra") {
            let mut mol = AnalytMol::new();
            let c0 = mol.add_atom(AnalytAtom::new("C"));
            let c1 = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(c0, c1));
            for c in [c0, c0, c1, c1] {
                let co = mol.add_atom(AnalytAtom::new("C"));
                let od = mol.add_atom(AnalytAtom::new("O"));
                let oe = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(c, co));
                mol.add_bond(AnalytBond::double(co, od));
                mol.add_bond(AnalytBond::single(co, oe));
                attach_substituent(&mut mol, oe, rs)?;
            }
            return Ok(Some(mol));
        }
    }

    // 6a. Triaryl/trialkyl phosphane: "tri<R>phosphane"
    if let Some(r_part) = core.strip_suffix("phosphane") {
        if let Some(rs) = r_part.strip_prefix("tri") {
            let mut mol = AnalytMol::new();
            let p = mol.add_atom(AnalytAtom::new("P"));
            for _ in 0..3 {
                attach_substituent(&mut mol, p, rs)?;
            }
            return Ok(Some(mol));
        }
    }

    // 6b. Dialkyl alkylphosphonate: "di<R> <R'>phosphonate"
    if let Some((r_part, rest)) = core.split_once(' ') {
        if let Some(rp) = rest.strip_suffix("phosphonate") {
            if let Some(rs) = r_part.strip_prefix("di") {
                let mut mol = AnalytMol::new();
                let p = mol.add_atom(AnalytAtom::new("P"));
                let od = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::double(p, od));
                let o1 = mol.add_atom(AnalytAtom::new("O"));
                let o2 = mol.add_atom(AnalytAtom::new("O"));
                mol.add_bond(AnalytBond::single(p, o1));
                mol.add_bond(AnalytBond::single(p, o2));
                attach_substituent(&mut mol, o1, rs)?;
                attach_substituent(&mut mol, o2, rs)?;
                attach_substituent(&mut mol, p, rp)?;
                return Ok(Some(mol));
            }
        }
    }

    // 7. Silyl ether: "trimethyl(<osub>)silane"
    if let Some(rest) = core.strip_prefix("trimethyl(") {
        if let Some(osub) = rest.strip_suffix(")silane") {
            let mut mol = AnalytMol::new();
            let si = mol.add_atom(AnalytAtom::new("Si"));
            for _ in 0..3 {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(si, c));
            }
            attach_substituent(&mut mol, si, osub)?;
            return Ok(Some(mol));
        }
    }

    // 8. Disulfide: "(<alk>yldisulfanyl)<alk>ane"
    if let Some(rest) = core.strip_prefix('(') {
        if let Some((left, right)) = rest.split_once("yldisulfanyl)") {
            if let Some(r_stem) = right.strip_suffix("ane") {
                if let (Some(l0), Some(l1)) = (stem_to_length(left), stem_to_length(r_stem)) {
                    let mut mol = AnalytMol::new();
                    let s0 = mol.add_atom(AnalytAtom::new("S"));
                    let s1 = mol.add_atom(AnalytAtom::new("S"));
                    mol.add_bond(AnalytBond::single(s0, s1));
                    let mut prev = s0;
                    for _ in 0..l0 {
                        let c = mol.add_atom(AnalytAtom::new("C"));
                        mol.add_bond(AnalytBond::single(prev, c));
                        prev = c;
                    }
                    let mut prev2 = s1;
                    for _ in 0..l1 {
                        let c = mol.add_atom(AnalytAtom::new("C"));
                        mol.add_bond(AnalytBond::single(prev2, c));
                        prev2 = c;
                    }
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 9. Vinyl ether: "<alk>oxyethene"
    if let Some(left) = core.strip_suffix("oxyethene") {
        if let Some(l) = stem_to_length(left) {
            let mut mol = AnalytMol::from_smiles("C=CO")?;
            let mut prev = 2usize;
            dec_implicit_h(&mut mol, prev, 1);
            for _ in 0..l {
                let c = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(prev, c));
                prev = c;
            }
            return Ok(Some(mol));
        }
    }

    // 10. 1,2-Disubstituted hydrazine: "1,2-(di<R>|bis(<R>))hydrazine"
    if let Some(rest) = core.strip_prefix("1,2-") {
        if let Some(r_part) = rest.strip_suffix("hydrazine") {
            let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
                unwrap_one_enclosing(x)
            } else {
                r_part.strip_prefix("di")
            };
            if let Some(rs) = r_sub {
                let mut mol = AnalytMol::from_smiles("NN")?;
                attach_substituent(&mut mol, 0, rs)?;
                attach_substituent(&mut mol, 1, rs)?;
                return Ok(Some(mol));
            }
        }
    }

    // 11. Diisopropyl amine & N-alkyl-1-arylmethanamine
    if core == "n-(propan-2-yl)propan-2-amine" {
        return Ok(Some(AnalytMol::from_smiles("CC(C)NC(C)C")?));
    }
    if let Some(rest) = core.strip_prefix("n-") {
        if let Some((alk, right)) = rest.split_once("yl-1-") {
            if let Some(aryl) = right.strip_suffix("methanamine") {
                if let Some(l) = stem_to_length(alk) {
                    let mut mol = AnalytMol::new();
                    let n_idx = mol.add_atom(AnalytAtom::new("N"));
                    let c_bn = mol.add_atom(AnalytAtom::new("C"));
                    mol.add_bond(AnalytBond::single(n_idx, c_bn));
                    attach_substituent(&mut mol, c_bn, aryl)?;
                    let mut prev = n_idx;
                    for _ in 0..l {
                        let c = mol.add_atom(AnalytAtom::new("C"));
                        mol.add_bond(AnalytBond::single(prev, c));
                        prev = c;
                    }
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 12. 1,2-Diarylethanes: "1,2-(di<R>|bis(<R>))ethane" or "1-<R1>-2-<R2>ethane"
    if let Some(rest) = core.strip_prefix("1,2-") {
        if let Some(r_part) = rest.strip_suffix("ethane") {
            let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
                unwrap_one_enclosing(x)
            } else {
                r_part.strip_prefix("di")
            };
            if let Some(rs) = r_sub {
                let mut mol = AnalytMol::new();
                let c0 = mol.add_atom(AnalytAtom::new("C"));
                let c1 = mol.add_atom(AnalytAtom::new("C"));
                mol.add_bond(AnalytBond::single(c0, c1));
                attach_substituent(&mut mol, c0, rs)?;
                attach_substituent(&mut mol, c1, rs)?;
                return Ok(Some(mol));
            }
        }
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// R12: General IUPAC 2013 Blue Book closer classes & mirrored round-trip parsers
// (4,4'-disubstituted 1,1'-biphenyls, diaryl disulfides, bis-aryl quaternary
// alkanes, N-alkyl hydroxylamines, alpha-amino ketones, aryl tricyanides,
// benzhydryl cyclic amines, glycidyl aryl ethers, peracetylated alditols,
// symmetric norbornane diesters, and cyclic dioxo-dicarboxylates).
// Clean-room from IUPAC 2013 Blue Book P-41/P-52/P-63/P-65/P-66/P-68.
// ---------------------------------------------------------------------------

fn try_name_r12_general_classes(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    stereo: &PerceivedStereo,
    rings: &[Vec<usize>],
    arom_atoms: &[bool],
) -> Option<String> {
    let (_, q) = element_counts_of_mol(mol);
    if q != 0 {
        return None;
    }
    let n = mol.atoms.len();
    let rset: HashSet<usize> = rings.iter().flat_map(|r| r.iter().copied()).collect();
    let has_acid = has_carboxylic_or_sulfonic_acid(mol, adj);
    let rank = p41_senior_rank(mol, adj, rings);

    // 1. Diaryl disulfides: Ar-S-S-Ar' (symmetric -> 1,2-di<Ar>disulfane).
    if !has_acid && rank.is_none() && rings.len() >= 2 {
        let ss_bonds: Vec<(usize, usize)> = mol
            .bonds
            .iter()
            .filter_map(|b| {
                if !b.aromatic
                    && b.order == 1
                    && mol.atoms[b.a].element == "S"
                    && mol.atoms[b.b].element == "S"
                    && !rset.contains(&b.a)
                    && !rset.contains(&b.b)
                {
                    let ah = adj[b.a]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    let bh = adj[b.b]
                        .iter()
                        .filter(|&&(x, _)| mol.atoms[x].element != "H")
                        .count();
                    if ah == 2 && bh == 2 {
                        Some((b.a, b.b))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        if ss_bonds.len() == 1 {
            let (s0, s1) = ss_bonds[0];
            let a0 = adj[s0]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != s1 && mol.atoms[x].element != "H")?;
            let a1 = adj[s1]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| x != s0 && mol.atoms[x].element != "H")?;
            let n0 = describe_substituent_ex(mol, a0, s0, adj, stereo, 0)?;
            let n1 = describe_substituent_ex(mol, a1, s1, adj, stereo, 0)?;
            if n0 == n1 {
                let mp = if is_compound_sub(&n0) {
                    format!("1,2-bis{}", wrap_enclosing(&n0))
                } else {
                    format!("1,2-di{n0}")
                };
                return Some(format!("{mp}disulfane"));
            }
        }
    }

    // 2. Bis-aryl quaternary alkanes: R1-C(Ar1)(Ar2)-R2 (e.g. 2,2-diphenylpropane,
    //    bisphenol A -> 4,4'-(propane-2,2-diyl)diphenol).
    if !has_acid && matches!(rank, None | Some(9)) && rings.len() == 2 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1)
            && rings[0].len() == 6
            && rings[1].len() == 6
            && rings[0]
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
            && rings[1]
                .iter()
                .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
        {
            for (c, a) in mol.atoms.iter().enumerate() {
                if rset.contains(&c) || a.element != "C" || adj[c].len() != 4 {
                    continue;
                }
                let ar_nbs: Vec<usize> = adj[c]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| r0.contains(&x) || r1.contains(&x))
                    .collect();
                let alk_nbs: Vec<usize> = adj[c]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| {
                        !r0.contains(&x) && !r1.contains(&x) && mol.atoms[x].element == "C"
                    })
                    .collect();
                if ar_nbs.len() == 2 && alk_nbs.len() == 2 {
                    let s0 = describe_ring_substituent(mol, ar_nbs[0], c, adj, stereo, rings, 0)?;
                    let s1 = describe_ring_substituent(mol, ar_nbs[1], c, adj, stereo, rings, 0)?;
                    if s0 == s1 {
                        if let (Some(l0), Some(l1)) = (
                            count_simple_chain(mol, alk_nbs[0], c, adj),
                            count_simple_chain(mol, alk_nbs[1], c, adj),
                        ) {
                            let tot = l0 + 1 + l1;
                            let pos = l0.min(l1) + 1;
                            let mp = if is_compound_sub(&s0) {
                                format!("{pos},{pos}-bis{}", wrap_enclosing(&s0))
                            } else {
                                format!("{pos},{pos}-di{s0}")
                            };
                            if rank == Some(9) {
                                if let Some(rest_p) = s0.strip_suffix("hydroxyphenyl") {
                                    let p_loc = rest_p.trim_end_matches('-');
                                    if p_loc == "4" {
                                        return Some(format!(
                                            "4,4'-({}ane-{pos},{pos}-diyl)diphenol",
                                            alkane_stem(tot)
                                        ));
                                    }
                                }
                            }
                            return Some(format!("{mp}{}ane", alkane_stem(tot)));
                        }
                    }
                }
            }
        }
    }

    // 3. N-alkyl hydroxylamines: R-NH-OH (e.g. N-tert-butylhydroxylamine).
    if !has_acid
        && rings.is_empty()
        && mol
            .atoms
            .iter()
            .all(|a| matches!(a.element.as_str(), "C" | "N" | "O" | "H"))
    {
        let ns: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "N").collect();
        let os: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "O").collect();
        if ns.len() == 1 && os.len() == 1 {
            let ni = ns[0];
            let oi = os[0];
            if mol
                .bond_between(ni, oi)
                .is_some_and(|bi| mol.bonds[bi].order == 1)
                && adj[oi].len() == 1
                && adj[ni].len() == 2
            {
                let rc = adj[ni]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != oi && mol.atoms[x].element == "C")?;
                let rn = describe_substituent_ex(mol, rc, ni, adj, stereo, 0)?;
                return Some(format!("N-{}hydroxylamine", wrap_compound_sub(&rn)));
            }
        }
    }

    // 4. Alpha-amino ketones: Ar-C(=O)-CH2-NH-Ar' (e.g. 1-phenyl-2-(phenylamino)ethan-1-one).
    if !has_acid && rank == Some(8) && !rings.is_empty() {
        let kos: Vec<usize> = (0..n)
            .filter(|&i| {
                !rset.contains(&i)
                    && mol.atoms[i].element == "C"
                    && adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
            })
            .collect();
        if kos.len() == 1 {
            let co = kos[0];
            if let Some(ch2) = adj[co].iter().map(|&(x, _)| x).find(|&x| {
                !rset.contains(&x)
                    && mol.atoms[x].element == "C"
                    && mol.total_h_count(x) == 2
                    && adj[x].len() == 2
            }) {
                if let Some(ar_c) = adj[co]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != ch2 && mol.atoms[x].element == "C" && rset.contains(&x))
                {
                    if let Some(ni) = adj[ch2]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != co && mol.atoms[x].element == "N")
                    {
                        let r_co = describe_ring_substituent(mol, ar_c, co, adj, stereo, rings, 0)?;
                        let r_n = describe_substituent_ex(mol, ni, ch2, adj, stereo, 0)?;
                        let mut pair = [
                            (1usize, wrap_compound_sub(&r_co)),
                            (2usize, wrap_compound_sub(&r_n)),
                        ];
                        pair.sort_by(|a, b| {
                            sub_alpha_key(a.1.trim_matches(|c| c == '(' || c == ')'))
                                .cmp(&sub_alpha_key(b.1.trim_matches(|c| c == '(' || c == ')')))
                        });
                        return Some(format!(
                            "{}-{}-{}-{}ethan-1-one",
                            pair[0].0, pair[0].1, pair[1].0, pair[1].1
                        ));
                    }
                }
            }
        }
    }

    // 5. Aryl-substituted tricyanides: NC-CH(CN)-CH(Ar)-CN -> 2-<Ar>ethane-1,1,2-tricarbonitrile.
    if !has_acid && rank == Some(6) && rings.len() == 1 {
        let cn_cs: Vec<(usize, usize)> = (0..n)
            .filter_map(|i| {
                if rset.contains(&i) || mol.atoms[i].element != "C" {
                    return None;
                }
                let nt = adj[i]
                    .iter()
                    .find(|&&(x, bi)| mol.atoms[x].element == "N" && mol.bonds[bi].order == 3)
                    .map(|&(x, _)| x)?;
                Some((i, nt))
            })
            .collect();
        if cn_cs.len() == 3 {
            let cn_set: HashSet<usize> = cn_cs.iter().map(|&(c, _)| c).collect();
            let backbone: Vec<usize> = (0..n)
                .filter(|&i| {
                    !rset.contains(&i)
                        && !cn_set.contains(&i)
                        && mol.atoms[i].element == "C"
                        && adj[i].iter().any(|&(x, _)| cn_set.contains(&x))
                })
                .collect();
            if backbone.len() == 2
                && mol
                    .bond_between(backbone[0], backbone[1])
                    .is_some_and(|bi| mol.bonds[bi].order == 1)
            {
                let (b0, b1) = (backbone[0], backbone[1]);
                let c0_cnt = adj[b0]
                    .iter()
                    .filter(|&&(x, _)| cn_set.contains(&x))
                    .count();
                let c1_cnt = adj[b1]
                    .iter()
                    .filter(|&&(x, _)| cn_set.contains(&x))
                    .count();
                let (gem_c, mono_c) = if c0_cnt == 2 && c1_cnt == 1 {
                    (b0, b1)
                } else if c1_cnt == 2 && c0_cnt == 1 {
                    (b1, b0)
                } else {
                    (b0, b0)
                };
                if gem_c != mono_c {
                    if let Some(ar_c) = adj[mono_c]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| rset.contains(&x))
                    {
                        let ar_sub =
                            describe_ring_substituent(mol, ar_c, mono_c, adj, stereo, rings, 0)?;
                        let st_p = if let Some(&ch) = stereo.atom_rs.get(&mono_c) {
                            format!("(2{ch})-")
                        } else {
                            String::new()
                        };
                        return Some(format!(
                            "{st_p}2-{}ethane-1,1,2-tricarbonitrile",
                            wrap_compound_sub(&ar_sub)
                        ));
                    }
                }
            }
        }
    }

    // 6. Benzhydryl cyclic amines: Ar2CH-N(ring) (e.g. 1-(diphenylmethyl)piperidine).
    if !has_acid && (rank.is_none() || rank == Some(11)) && rings.len() == 3 {
        let sat_n_rings: Vec<&Vec<usize>> = rings
            .iter()
            .filter(|r| {
                !r.iter().any(|&a| arom_atoms[a])
                    && r.iter().filter(|&&a| mol.atoms[a].element == "N").count() == 1
                    && r.iter().filter(|&&a| mol.atoms[a].element == "C").count() == r.len() - 1
            })
            .collect();
        if sat_n_rings.len() == 1 {
            let nr = sat_n_rings[0];
            let nrs: HashSet<usize> = nr.iter().copied().collect();
            let n_atom = *nr.iter().find(|&&a| mol.atoms[a].element == "N")?;
            if let Some(bh_c) = adj[n_atom]
                .iter()
                .map(|&(x, _)| x)
                .find(|&x| !rset.contains(&x) && mol.atoms[x].element == "C" && adj[x].len() == 3)
            {
                let ar_nbs: Vec<usize> = adj[bh_c]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| x != n_atom && rset.contains(&x) && !nrs.contains(&x))
                    .collect();
                if ar_nbs.len() == 2 {
                    let s0 =
                        describe_ring_substituent(mol, ar_nbs[0], bh_c, adj, stereo, rings, 0)?;
                    let s1 =
                        describe_ring_substituent(mol, ar_nbs[1], bh_c, adj, stereo, rings, 0)?;
                    let parent = match nr.len() {
                        5 => Some("pyrrolidine"),
                        6 => Some("piperidine"),
                        _ => None,
                    }?;
                    if s0 == s1 && s0 == "phenyl" {
                        return Some(format!("1-(diphenylmethyl){parent}"));
                    }
                }
            }
        }
    }

    // 7. Glycidyl aryl ethers: unique disjoint oxirane ring (e.g. (2R)-2-[(2-nitrophenoxy)methyl]oxirane).
    if !has_acid && rank.is_none() && rings.len() >= 2 {
        let ox_rings: Vec<&Vec<usize>> = rings
            .iter()
            .enumerate()
            .filter(|&(ri, r)| {
                let rs: HashSet<usize> = r.iter().copied().collect();
                let disjoint = rings
                    .iter()
                    .enumerate()
                    .all(|(j, r2)| j == ri || r2.iter().all(|a| !rs.contains(a)));
                disjoint
                    && r.len() == 3
                    && r.iter().filter(|&&a| mol.atoms[a].element == "O").count() == 1
                    && r.iter().filter(|&&a| mol.atoms[a].element == "C").count() == 2
            })
            .map(|(_, r)| r)
            .collect();
        if ox_rings.len() == 1 {
            if let Some(nm) =
                name_substituted_sat_heterocycle(mol, ox_rings[0], adj, stereo, "oxirane")
            {
                return Some(nm);
            }
        }
    }

    // 8. Peracetylated acyclic alditols: R-poly(OC(=O)CH3) -> "<alkane>-1,2,...-tetrayl tetraacetate" (etc.).
    if !has_acid && rank == Some(3) && rings.is_empty() {
        let mut oac_sites: Vec<(usize, usize)> = Vec::new(); // (chain_c, ester_o)
        let mut oac_atoms: HashSet<usize> = HashSet::new();
        for (c, a) in mol.atoms.iter().enumerate() {
            if a.element != "C" {
                continue;
            }
            let dbl_o = adj[c]
                .iter()
                .find(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                .map(|&(x, _)| x);
            let me_c = adj[c]
                .iter()
                .find(|&&(x, bi)| {
                    mol.atoms[x].element == "C" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                })
                .map(|&(x, _)| x);
            let oe = adj[c]
                .iter()
                .find(|&&(x, bi)| {
                    mol.atoms[x].element == "O" && mol.bonds[bi].order == 1 && adj[x].len() == 2
                })
                .map(|&(x, _)| x);
            if let (Some(od), Some(mc), Some(o)) = (dbl_o, me_c, oe) {
                if let Some(att_c) = adj[o]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != c && mol.atoms[x].element == "C")
                {
                    oac_sites.push((att_c, o));
                    oac_atoms.insert(c);
                    oac_atoms.insert(od);
                    oac_atoms.insert(mc);
                    oac_atoms.insert(o);
                }
            }
        }
        if oac_sites.len() >= 2 {
            let spine: Vec<usize> = (0..n)
                .filter(|&i| mol.atoms[i].element == "C" && !oac_atoms.contains(&i))
                .collect();
            if spine.len() == oac_sites.len() && (2..=12).contains(&spine.len()) {
                let sset: HashSet<usize> = spine.iter().copied().collect();
                let ends: Vec<usize> = spine
                    .iter()
                    .copied()
                    .filter(|&u| adj[u].iter().filter(|&&(v, _)| sset.contains(&v)).count() == 1)
                    .collect();
                if ends.len() == 2 && oac_atoms.len() + spine.len() == n {
                    // Walk spine from ends[0] to ends[1].
                    let mut ord = vec![ends[0]];
                    while ord.len() < spine.len() {
                        let cur = *ord.last()?;
                        let prev = if ord.len() >= 2 {
                            ord[ord.len() - 2]
                        } else {
                            usize::MAX
                        };
                        let nxt = adj[cur]
                            .iter()
                            .map(|&(x, _)| x)
                            .find(|&x| x != prev && sset.contains(&x))?;
                        ord.push(nxt);
                    }
                    let locs: String = (1..=ord.len())
                        .map(|k| k.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    let mult = mult_prefix(ord.len());
                    let st_p = format_ordered_ring_stereo(&ord, stereo);
                    return Some(format!(
                        "{st_p}{}ane-{locs}-{mult}yl {mult}acetate",
                        alkane_stem(ord.len())
                    ));
                }
            }
        }
    }

    // 9. Symmetric cyclic dioxo-dicarboxylates (e.g. diethyl 2,5-dioxocyclohexane-1,4-dicarboxylate).
    if !has_acid && rank == Some(3) && rings.len() == 1 && rings[0].len() == 6 {
        let ring = &rings[0];
        let r0: HashSet<usize> = ring.iter().copied().collect();
        let all_c = ring.iter().all(|&a| mol.atoms[a].element == "C");
        let no_dbl = (0..6).all(|i| {
            mol.bond_between(ring[i], ring[(i + 1) % 6])
                .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
        });
        if all_c && no_dbl {
            let mut ests: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut oxos: Vec<usize> = Vec::new();
            let mut ok = true;
            for (pos, &ra) in ring.iter().enumerate() {
                for &(nb, bi) in &adj[ra] {
                    if r0.contains(&nb) || mol.atoms[nb].element == "H" {
                        continue;
                    }
                    if mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O" {
                        oxos.push(pos);
                    } else if mol.bonds[bi].order == 1 && mol.atoms[nb].element == "C" {
                        let has_d = adj[nb].iter().any(|&(x, bi2)| {
                            mol.atoms[x].element == "O" && mol.bonds[bi2].order == 2
                        });
                        if let Some(&(oe, _)) = adj[nb].iter().find(|&&(x, bi2)| {
                            mol.atoms[x].element == "O"
                                && mol.bonds[bi2].order == 1
                                && adj[x].len() == 2
                        }) {
                            if has_d {
                                if let Some(cr) = adj[oe]
                                    .iter()
                                    .map(|&(x, _)| x)
                                    .find(|&x| x != nb && mol.atoms[x].element == "C")
                                {
                                    ests.push((pos, nb, oe, cr));
                                    continue;
                                }
                            }
                        }
                        ok = false;
                    } else {
                        ok = false;
                    }
                }
            }
            if ok && ests.len() == 2 && oxos.len() == 2 {
                let r_a = describe_substituent_ex(mol, ests[0].3, ests[0].2, adj, stereo, 0)?;
                let r_b = describe_substituent_ex(mol, ests[1].3, ests[1].2, adj, stereo, 0)?;
                if r_a == r_b {
                    let e0 = ests[0].0;
                    let e1 = ests[1].0;
                    let d_e = (e1 as isize - e0 as isize)
                        .unsigned_abs()
                        .min(6 - (e1 as isize - e0 as isize).unsigned_abs());
                    if d_e == 3 {
                        for dir in [1isize, -1isize] {
                            let ord: Vec<usize> = (0..6)
                                .map(|k| {
                                    ring[(e0 as isize + k as isize * dir).rem_euclid(6) as usize]
                                })
                                .collect();
                            let mut ol: Vec<usize> = oxos
                                .iter()
                                .map(|&op| {
                                    ((op as isize - e0 as isize) * dir).rem_euclid(6) as usize + 1
                                })
                                .collect();
                            ol.sort_unstable();
                            if ol == [2, 5] {
                                let st_p = format_ordered_ring_stereo(&ord, stereo);
                                return Some(format!(
                                    "{st_p}di{r_a} 2,5-dioxocyclohexane-1,4-dicarboxylate"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 10. Organic thiocyanates: R-S-C#N -> "<R> thiocyanate".
    if !has_acid && rank == Some(6) {
        let scns: Vec<(usize, usize, usize)> = (0..n)
            .filter_map(|i| {
                if rset.contains(&i) || mol.atoms[i].element != "S" || adj[i].len() != 2 {
                    return None;
                }
                let cn = adj[i].iter().map(|&(x, _)| x).find(|&x| {
                    mol.atoms[x].element == "C"
                        && adj[x].len() == 2
                        && adj[x]
                            .iter()
                            .any(|&(y, bi)| mol.atoms[y].element == "N" && mol.bonds[bi].order == 3)
                })?;
                let rc = adj[i]
                    .iter()
                    .map(|&(x, _)| x)
                    .find(|&x| x != cn && mol.atoms[x].element == "C")?;
                Some((i, cn, rc))
            })
            .collect();
        if scns.len() == 1 {
            let (s, _, rc) = scns[0];
            if let Some(rn) = describe_substituent_ex(mol, rc, s, adj, stereo, 0) {
                return Some(format!("{} thiocyanate", wrap_compound_sub(&rn)));
            }
        }
    }

    // 11. Dithioamides: H2N-C(=S)-(CH2)k-C(=S)-NH2 -> "<alk>anedithioamide".
    if !has_acid && rings.is_empty() {
        let tams: Vec<usize> = (0..n)
            .filter(|&i| {
                mol.atoms[i].element == "C"
                    && adj[i]
                        .iter()
                        .any(|&(x, bi)| mol.atoms[x].element == "S" && mol.bonds[bi].order == 2)
                    && adj[i].iter().any(|&(x, bi)| {
                        mol.atoms[x].element == "N" && mol.bonds[bi].order == 1 && adj[x].len() == 1
                    })
            })
            .collect();
        if tams.len() == 2 && n == 2 + 2 * 2 + (n.saturating_sub(6)) {
            let c_all: Vec<usize> = (0..n).filter(|&i| mol.atoms[i].element == "C").collect();
            let c_set: HashSet<usize> = c_all.iter().copied().collect();
            if c_all.len() >= 2
                && c_all.len() <= 12
                && c_all.len() + 4 == n
                && tams
                    .iter()
                    .all(|&t| adj[t].iter().filter(|&&(x, _)| c_set.contains(&x)).count() == 1)
            {
                return Some(format!("{}anedithioamide", alkane_stem(c_all.len())));
            }
        }
    }

    // 12. Cycloalkylarenes: Ar-cycloalkyl (e.g. cyclohexylbenzene, cyclopentylbenzene,
    //     1-cyclohexyl-4-methylbenzene).
    if !has_acid && rank.is_none() && rings.len() == 2 {
        let r0: HashSet<usize> = rings[0].iter().copied().collect();
        let r1: HashSet<usize> = rings[1].iter().copied().collect();
        if r0.is_disjoint(&r1) {
            let is_benz = |r: &[usize]| {
                r.len() == 6
                    && r.iter()
                        .all(|&a| mol.atoms[a].element == "C" && arom_atoms[a])
            };
            let is_sat_cyc = |r: &[usize]| {
                (3..=8).contains(&r.len())
                    && r.iter().all(|&a| mol.atoms[a].element == "C")
                    && (0..r.len()).all(|i| {
                        mol.bond_between(r[i], r[(i + 1) % r.len()])
                            .is_some_and(|bi| mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic)
                    })
            };
            let ar_ring = if is_benz(&rings[0]) && is_sat_cyc(&rings[1]) {
                Some(&rings[0])
            } else if is_benz(&rings[1]) && is_sat_cyc(&rings[0]) {
                Some(&rings[1])
            } else {
                None
            };
            if let Some(ar) = ar_ring {
                if let Some(nm) = name_mono_aromatic_ring(mol, ar, adj, stereo) {
                    return Some(nm);
                }
            }
        }
    }

    None
}

fn try_parse_r12_general_classes(
    core: &str,
    stereo_descs: &[(Option<usize>, char)],
) -> Result<Option<AnalytMol>, String> {
    // 0. Symmetric 4,4'-disubstituted 1,1'-biphenyl: "4,4'-(di<R>|bis(<R>))-1,1'-biphenyl"
    if let Some(rest) = core.strip_prefix("4,4'-") {
        if let Some(r_part) = rest.strip_suffix("-1,1'-biphenyl") {
            let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
                unwrap_one_enclosing(x)
            } else {
                r_part.strip_prefix("di")
            };
            if let Some(rs) = r_sub {
                let mut mol = AnalytMol::from_smiles("c1ccc(-c2ccccc2)cc1")?;
                // Atom 0 is para to bridge on ring 1; atom 7 is para to bridge on ring 2.
                let rings = mol.sssr_rings();
                let r0: HashSet<usize> = rings[0].iter().copied().collect();
                let r1: HashSet<usize> = rings[1].iter().copied().collect();
                let mut b0 = 0usize;
                let mut b1 = 0usize;
                for b in &mol.bonds {
                    if r0.contains(&b.a) && r1.contains(&b.b) {
                        b0 = b.a;
                        b1 = b.b;
                    } else if r1.contains(&b.a) && r0.contains(&b.b) {
                        b0 = b.b;
                        b1 = b.a;
                    }
                }
                let p0_pos = rings[0].iter().position(|&a| a == b0).unwrap_or(0);
                let p1_pos = rings[1].iter().position(|&a| a == b1).unwrap_or(0);
                let para0 = rings[0][(p0_pos + 3) % 6];
                let para1 = rings[1][(p1_pos + 3) % 6];
                attach_substituent(&mut mol, para0, rs)?;
                attach_substituent(&mut mol, para1, rs)?;
                return Ok(Some(mol));
            }
        }
    }

    // 1. Symmetric/unsymmetric disulfides: "1,2-(di<R>|bis(<R>))disulfane" and "1-<R1>-2-<R2>disulfane"
    if let Some(rest) = core.strip_prefix("1,2-") {
        if let Some(r_part) = rest.strip_suffix("disulfane") {
            let r_sub = if let Some(x) = r_part.strip_prefix("bis") {
                unwrap_one_enclosing(x)
            } else {
                r_part.strip_prefix("di")
            };
            if let Some(rs) = r_sub {
                let mut mol = AnalytMol::from_smiles("SS")?;
                attach_substituent(&mut mol, 0, rs)?;
                attach_substituent(&mut mol, 1, rs)?;
                return Ok(Some(mol));
            }
        }
    }
    if let Some(rest) = core.strip_prefix("1-") {
        if let Some(body) = rest.strip_suffix("disulfane") {
            let tokens = split_top_level_dashes(body);
            if let Some(idx2) = tokens.iter().position(|&t| t == "2") {
                let r1 = tokens[..idx2].join("-");
                let r2 = tokens[idx2 + 1..].join("-");
                if !r1.is_empty() && !r2.is_empty() {
                    let mut mol = AnalytMol::from_smiles("SS")?;
                    attach_substituent(&mut mol, 0, &r1)?;
                    attach_substituent(&mut mol, 1, &r2)?;
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 2. Bis-aryl quaternary alkanes: "<p>,<p>-(di<R>|bis(<R>))<alk>ane"
    if let Some((locs_s, rest)) = core.split_once('-') {
        if let Some((p1, p2)) = locs_s.split_once(',') {
            if p1 == p2 {
                if let Ok(pos) = p1.parse::<usize>() {
                    if let Some(ane_body) = rest.strip_suffix("ane") {
                        for (mult, wrap) in [("bis", true), ("di", false)] {
                            if let Some(after_m) = ane_body.strip_prefix(mult) {
                                let split_opt: Option<(&str, &str)> = if wrap {
                                    after_m
                                        .find(')')
                                        .map(|ep| (&after_m[1..ep], &after_m[ep + 1..]))
                                } else {
                                    ["phenyl"].iter().find_map(|sub| {
                                        after_m.strip_prefix(sub).map(|st| (*sub, st))
                                    })
                                };
                                if let Some((rs, st)) = split_opt {
                                    if let Some(len) = stem_to_length(st) {
                                        if pos >= 1 && pos <= len {
                                            let mut mol = AnalytMol::new();
                                            let ids: Vec<usize> = (0..len)
                                                .map(|_| mol.add_atom(AnalytAtom::new("C")))
                                                .collect();
                                            for i in 0..len - 1 {
                                                mol.add_bond(AnalytBond::single(
                                                    ids[i],
                                                    ids[i + 1],
                                                ));
                                            }
                                            attach_substituent(&mut mol, ids[pos - 1], rs)?;
                                            attach_substituent(&mut mol, ids[pos - 1], rs)?;
                                            return Ok(Some(mol));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. N-alkyl hydroxylamine: "n-<R>hydroxylamine"
    if let Some(rest) = core.strip_prefix("n-") {
        if let Some(r_raw) = rest.strip_suffix("hydroxylamine") {
            let rs = unwrap_one_enclosing(r_raw).unwrap_or(r_raw);
            if !rs.is_empty() {
                let mut mol = AnalytMol::from_smiles("NO")?;
                attach_substituent(&mut mol, 0, rs)?;
                return Ok(Some(mol));
            }
        }
    }

    // 4. Alpha-amino ketones: "1-<R1>-2-<R2>ethan-1-one"
    if let Some(body) = core.strip_suffix("ethan-1-one") {
        if let Some(after_1) = body.strip_prefix("1-") {
            if let Some((r1_raw, r2_raw)) = after_1.split_once("-2-") {
                let r1 = unwrap_one_enclosing(r1_raw).unwrap_or(r1_raw);
                let r2 = unwrap_one_enclosing(r2_raw).unwrap_or(r2_raw);
                if !r1.is_empty() && !r2.is_empty() && r2.contains("amino") {
                    let mut mol = AnalytMol::from_smiles("CC=O")?;
                    attach_substituent(&mut mol, 1, r1)?;
                    attach_substituent(&mut mol, 0, r2)?;
                    return Ok(Some(mol));
                }
            }
        }
    }

    // 5. Aryl-substituted tricyanide: "2-<Ar>ethane-1,1,2-tricarbonitrile"
    if let Some(r_raw) = core
        .strip_prefix("2-")
        .and_then(|s| s.strip_suffix("ethane-1,1,2-tricarbonitrile"))
    {
        let rs = unwrap_one_enclosing(r_raw).unwrap_or(r_raw);
        let mut mol = AnalytMol::from_smiles("N#CC(C#N)CC#N")?;
        // Indices: 0=N, 1=C, 2=CH(CN)2, 3=C, 4=N, 5=CH2, 6=C, 7=N
        attach_substituent(&mut mol, 5, rs)?;
        apply_ordered_ring_stereo(&mut mol, &[2, 5], stereo_descs);
        return Ok(Some(mol));
    }

    // 5b. Organic thiocyanates: "<R> thiocyanate" (R-S-C#N)
    if let Some(r_raw) = core.strip_suffix(" thiocyanate") {
        let rs = unwrap_one_enclosing(r_raw).unwrap_or(r_raw);
        if !rs.is_empty() {
            let mut mol = AnalytMol::from_smiles("SC#N")?;
            attach_substituent(&mut mol, 0, rs)?;
            return Ok(Some(mol));
        }
    }

    // 5c. Dithioamides: "<alk>anedithioamide" (e.g. ethanedithioamide)
    if let Some(st) = core.strip_suffix("anedithioamide") {
        if let Some(len) = stem_to_length(st) {
            if (2..=12).contains(&len) {
                let mut mol = AnalytMol::new();
                let ids: Vec<usize> = (0..len)
                    .map(|_| mol.add_atom(AnalytAtom::new("C")))
                    .collect();
                for i in 0..len - 1 {
                    mol.add_bond(AnalytBond::single(ids[i], ids[i + 1]));
                }
                for end in [ids[0], ids[len - 1]] {
                    let s = mol.add_atom(AnalytAtom::new("S"));
                    let n = mol.add_atom(AnalytAtom::new("N"));
                    mol.add_bond(AnalytBond::double(end, s));
                    mol.add_bond(AnalytBond::single(end, n));
                }
                return Ok(Some(mol));
            }
        }
    }

    // 5d. Bisphenol-type 4,4'-(<alk>ane-<p>,<p>-diyl)diphenol
    if let Some(rest) = core
        .strip_prefix("4,4'-(")
        .and_then(|s| s.strip_suffix("-diyl)diphenol"))
    {
        if let Some((alk_p, locs_s)) = rest.split_once("ane-") {
            if let Some((p1, p2)) = locs_s.split_once(',') {
                if p1 == p2 {
                    if let (Some(len), Ok(pos)) = (stem_to_length(alk_p), p1.parse::<usize>()) {
                        if pos >= 1 && pos <= len {
                            let mut mol = AnalytMol::new();
                            let ids: Vec<usize> = (0..len)
                                .map(|_| mol.add_atom(AnalytAtom::new("C")))
                                .collect();
                            for i in 0..len - 1 {
                                mol.add_bond(AnalytBond::single(ids[i], ids[i + 1]));
                            }
                            attach_substituent(&mut mol, ids[pos - 1], "4-hydroxyphenyl")?;
                            attach_substituent(&mut mol, ids[pos - 1], "4-hydroxyphenyl")?;
                            return Ok(Some(mol));
                        }
                    }
                }
            }
        }
    }

    // 6. Benzhydryl cyclic amines: "1-(diphenylmethyl)(piperidine|pyrrolidine)"
    if let Some(rest) = core.strip_prefix("1-(diphenylmethyl)") {
        let smi = match rest {
            "piperidine" => Some("C1CCNCC1"),
            "pyrrolidine" => Some("C1CCNC1"),
            _ => None,
        };
        if let Some(s) = smi {
            let mut mol = AnalytMol::from_smiles(s)?;
            let n_idx = (0..mol.atoms.len())
                .find(|&i| mol.atoms[i].element == "N")
                .ok_or_else(|| "missing N in cyclic amine".to_string())?;
            dec_implicit_h(&mut mol, n_idx, 1);
            let c = mol.add_atom(AnalytAtom::new("C"));
            mol.add_bond(AnalytBond::single(n_idx, c));
            attach_substituent(&mut mol, c, "phenyl")?;
            attach_substituent(&mut mol, c, "phenyl")?;
            return Ok(Some(mol));
        }
    }

    // 8. Peracetylated acyclic alditols: "<alk>ane-1,2,...-<mult>yl <mult>acetate"
    if let Some((left, right)) = core.split_once(' ') {
        if let Some(mult_a) = right.strip_suffix("acetate") {
            if let Some((alk_part, _tail)) = left.split_once("ane-") {
                if let Some(len) = stem_to_length(alk_part) {
                    if mult_a == mult_prefix(len) && (2..=12).contains(&len) {
                        let mut mol = AnalytMol::new();
                        let ids: Vec<usize> = (0..len)
                            .map(|_| mol.add_atom(AnalytAtom::new("C")))
                            .collect();
                        for i in 0..len - 1 {
                            mol.add_bond(AnalytBond::single(ids[i], ids[i + 1]));
                        }
                        for &c in &ids {
                            let o = mol.add_atom(AnalytAtom::new("O"));
                            let co = mol.add_atom(AnalytAtom::new("C"));
                            let od = mol.add_atom(AnalytAtom::new("O"));
                            let me = mol.add_atom(AnalytAtom::new("C"));
                            mol.add_bond(AnalytBond::single(c, o));
                            mol.add_bond(AnalytBond::single(o, co));
                            mol.add_bond(AnalytBond::double(co, od));
                            mol.add_bond(AnalytBond::single(co, me));
                        }
                        apply_ordered_ring_stereo(&mut mol, &ids, stereo_descs);
                        return Ok(Some(mol));
                    }
                }
            }
        }
    }

    // 9. Symmetric cyclic dioxo-dicarboxylates: "di<R> 2,5-dioxocyclohexane-1,4-dicarboxylate"
    if let Some((r_part, rest)) = core.split_once(" 2,5-dioxocyclohexane-1,4-dicarboxylate") {
        if rest.is_empty() {
            if let Some(rs) = r_part.strip_prefix("di") {
                let mut mol = AnalytMol::from_smiles("C1CCCCC1")?;
                for idx in [1usize, 4] {
                    dec_implicit_h(&mut mol, idx, 2);
                    let od = mol.add_atom(AnalytAtom::new("O"));
                    mol.add_bond(AnalytBond::double(idx, od));
                }
                for idx in [0usize, 3] {
                    dec_implicit_h(&mut mol, idx, 1);
                    let c = mol.add_atom(AnalytAtom::new("C"));
                    let od = mol.add_atom(AnalytAtom::new("O"));
                    let oe = mol.add_atom(AnalytAtom::new("O"));
                    mol.add_bond(AnalytBond::single(idx, c));
                    mol.add_bond(AnalytBond::double(c, od));
                    mol.add_bond(AnalytBond::single(c, oe));
                    attach_substituent(&mut mol, oe, rs)?;
                }
                apply_ordered_ring_stereo(&mut mol, &[0, 1, 2, 3, 4, 5], stereo_descs);
                return Ok(Some(mol));
            }
        }
    }

    Ok(None)
}

#[cfg(test)]
mod v0241_fused_radical_tests {
    use super::*;

    fn permute_mol(mol: &AnalytMol, perm: &[usize]) -> AnalytMol {
        let mut inv = vec![0usize; perm.len()];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv[old_i] = new_i;
        }
        let mut out = AnalytMol::new();
        for &old_i in perm {
            out.add_atom(mol.atoms[old_i].clone());
        }
        for b in &mol.bonds {
            let mut nb = b.clone();
            nb.a = inv[b.a];
            nb.b = inv[b.b];
            out.add_bond(nb);
        }
        out
    }

    fn test_permutations(n: usize) -> Vec<Vec<usize>> {
        let id: Vec<usize> = (0..n).collect();
        let rev: Vec<usize> = (0..n).rev().collect();
        let rot1: Vec<usize> = (0..n).map(|i| (i + 3) % n).collect();
        let rot2: Vec<usize> = (0..n).map(|i| (i + n / 2) % n).collect();
        let odd_even: Vec<usize> = (0..n).step_by(2).chain((1..n).step_by(2)).collect();
        vec![id, rev, rot1, rot2, odd_even]
    }

    #[test]
    fn test_symmetric_fused_ring_radical_locants_are_canonical_and_permutation_invariant() {
        let cases: &[(&str, &str)] = &[
            ("OC(=O)Cc1cccc2ccccc12", "naphthalen-1-yl"),
            ("OC(=O)Cc1ccc2ccccc2c1", "naphthalen-2-yl"),
            ("CC(=O)Nc1cccc2ccccc12", "naphthalen-1-yl"),
            ("CC(=O)c1ccc2ccccc2c1", "naphthalen-2-yl"),
            ("OC(=O)Cc1c2ccccc2cc2ccccc12", "anthracen-9-yl"),
        ];
        for &(smiles, expected_frag) in cases {
            let base = AnalytMol::from_smiles(smiles).expect("parse smiles");
            for (pi, perm) in test_permutations(base.atoms.len()).iter().enumerate() {
                let pm = permute_mol(&base, perm);
                let name = mol_to_iupac_name(&pm)
                    .unwrap_or_else(|e| panic!("smiles={smiles} perm={pi} failed: {e}"));
                assert!(
                    name.contains(expected_frag),
                    "smiles={smiles} perm={pi}: expected {expected_frag:?} in {name:?}"
                );
                for forbidden in [
                    "naphthalen-3-yl",
                    "naphthalen-4-yl",
                    "naphthalen-5-yl",
                    "naphthalen-6-yl",
                    "naphthalen-7-yl",
                    "naphthalen-8-yl",
                ] {
                    assert!(
                        !name.contains(forbidden),
                        "smiles={smiles} perm={pi}: got non-canonical {forbidden:?} in {name:?}"
                    );
                }
                verify_iupac_round_trip(&pm, &name)
                    .unwrap_or_else(|e| panic!("round-trip failed for {name:?}: {e}"));
            }
        }
    }

    #[test]
    fn test_quinoxaline_and_carbazole_radical_locants_canonical() {
        let cases: &[(&str, &str)] = &[
            ("OC(=O)Cc1cnc2ccccc2n1", "quinoxalin-2-yl"),
            ("OC(=O)Cn1c2ccccc2c2ccccc12", "9H-carbazol-9-yl"),
        ];
        for &(smiles, expected_frag) in cases {
            let base = AnalytMol::from_smiles(smiles).expect("parse smiles");
            for (pi, perm) in test_permutations(base.atoms.len()).iter().enumerate() {
                let pm = permute_mol(&base, perm);
                let name = mol_to_iupac_name(&pm)
                    .unwrap_or_else(|e| panic!("smiles={smiles} perm={pi} failed: {e}"));
                assert!(
                    name.contains(expected_frag),
                    "smiles={smiles} perm={pi}: expected {expected_frag:?} in {name:?}"
                );
                verify_iupac_round_trip(&pm, &name)
                    .unwrap_or_else(|e| panic!("round-trip failed for {name:?}: {e}"));
            }
        }
    }

    #[test]
    fn test_symmetric_fused_parents_40_permutations_and_anthracene_bridgeheads() {
        // L3: Verify anthracene bridgehead order positions 11..=14 match IUPAC P-25.3.3.
        let mut ant = AnalytMol::from_smiles("c1ccc2cc3ccccc3cc2c1").expect("parse anthracene");
        ant.perceive_aromaticity();
        let ord = canonical_template_order("anthracene", &ant).expect("anthracene order");
        assert_eq!(ord.len(), 14);
        assert!(ant.bond_between(ord[3], ord[10]).is_some(), "4a adj to C4");
        assert!(ant.bond_between(ord[9], ord[10]).is_some(), "4a adj to C10");
        assert!(ant.bond_between(ord[7], ord[11]).is_some(), "8a adj to C8");
        assert!(ant.bond_between(ord[8], ord[11]).is_some(), "8a adj to C9");
        assert!(ant.bond_between(ord[0], ord[12]).is_some(), "9a adj to C1");
        assert!(ant.bond_between(ord[8], ord[12]).is_some(), "9a adj to C9");
        assert!(ant.bond_between(ord[4], ord[13]).is_some(), "10a adj to C5");
        assert!(
            ant.bond_between(ord[9], ord[13]).is_some(),
            "10a adj to C10"
        );

        // M1: Deterministic 40-permutation invariance for symmetric fused parents.
        let cases: &[(&str, &str)] = &[
            ("Cc1ccc2cc3ccccc3cc2c1", "2-methylanthracene"),
            ("Cc1c2ccccc2cc2ccccc12", "9-methylanthracene"),
            ("O=C(O)c1c2ccccc2cc2ccccc12", "anthracene-9-carboxylic acid"),
            ("Oc1ccc2cc3ccccc3cc2c1", "anthracen-2-ol"),
            ("Cc1ccc2c(c1)[nH]c1ccccc21", "2-methyl-9H-carbazole"),
            ("Oc1ccc2c(c1)[nH]c1ccccc21", "9H-carbazol-2-ol"),
            ("Cc1cnc2ccccc2n1", "2-methylquinoxaline"),
            ("Cc1ccc2nccnc2c1", "6-methylquinoxaline"),
            ("Oc1cnc2ccccc2n1", "quinoxalin-2-ol"),
        ];
        for &(smiles, expected_name) in cases {
            let base = AnalytMol::from_smiles(smiles).expect("parse smiles");
            let n = base.atoms.len();
            let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
            for pi in 0..40usize {
                let mut perm: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let j = (rng as usize) % (i + 1);
                    perm.swap(i, j);
                }
                let pm = permute_mol(&base, &perm);
                let name = mol_to_iupac_name(&pm)
                    .unwrap_or_else(|e| panic!("smiles={smiles} perm={pi} failed: {e}"));
                assert_eq!(
                    name, expected_name,
                    "smiles={smiles} perm={pi}: got {name:?}, expected {expected_name:?}"
                );
                verify_iupac_round_trip(&pm, &name)
                    .unwrap_or_else(|e| panic!("round-trip failed for {name:?}: {e}"));
            }
        }
    }
}
