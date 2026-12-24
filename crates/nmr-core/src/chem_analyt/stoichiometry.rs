//! Clean-room chemical reaction canvas perception, atom balance verification,
//! and limiting-reagent stoichiometry solver.
//!
//! Provenance: original clean-room design implementing standard stoichiometric
//! conservation laws and geometric arrow-relative reaction layout perception.

use crate::chem_analyt::mass_props::{
    element_counts_of_mol, hill_formula, molecular_weight, parse_formula_counts, ElementCounts,
};
use crate::chem_analyt::AnalytMol;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type CanvasBox = [f64; 4];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionArrow {
    pub id: usize,
    pub from: (f64, f64),
    pub to: (f64, f64),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionCaption {
    pub id: usize,
    pub text: String,
    pub bbox: CanvasBox,
    pub pinned_on_arrow: Option<(usize, bool)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReactionRole {
    Reactant,
    ReagentAbove,
    ReagentBelow,
    Product,
}

impl ReactionRole {
    pub fn is_reagent_or_condition(&self) -> bool {
        matches!(
            self,
            ReactionRole::ReagentAbove | ReactionRole::ReagentBelow
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceivedMolecule {
    pub mol_index: usize,
    pub role: ReactionRole,
    pub formula: String,
    pub mw: f64,
    pub bbox: CanvasBox,
    pub attached_yield_percent: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceivedConditionText {
    pub caption_id: usize,
    pub role: ReactionRole,
    pub raw_text: String,
    pub items: Vec<String>,
    pub is_inert_atmosphere: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceivedReactionStep {
    pub arrow_id: usize,
    pub reactants: Vec<PerceivedMolecule>,
    pub reagents_above: Vec<PerceivedMolecule>,
    pub reagents_below: Vec<PerceivedMolecule>,
    pub condition_texts: Vec<PerceivedConditionText>,
    pub products: Vec<PerceivedMolecule>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomBalanceReport {
    pub balanced: bool,
    pub reactant_counts: ElementCounts,
    pub product_counts: ElementCounts,
    pub delta_counts: BTreeMap<String, isize>,
    pub summary: String,
}

pub fn parse_yield_caption(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "quant" || lower == "quant." || lower == "quantitative" {
        return Some(100.0);
    }
    if lower == "trace" || lower == "traces" {
        return Some(0.0);
    }
    // Look for a numeric token followed immediately (or after whitespace) by '%'.
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            // Walk backward to gather number.
            let mut end = i;
            while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                end -= 1;
            }
            let mut start = end;
            while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
                start -= 1;
            }
            if start < end {
                if let Ok(val) = trimmed[start..end].parse::<f64>() {
                    if val.is_finite() && (0.0..=100.0).contains(&val) {
                        return Some(val);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

pub fn split_condition_items(text: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;

    for ch in text.chars() {
        match ch {
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                cur.push(ch);
            }
            '[' => {
                bracket_depth += 1;
                cur.push(ch);
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' | ';' | '\n' if paren_depth == 0 && bracket_depth == 0 => {
                let s = cur.trim();
                if !s.is_empty() {
                    items.push(s.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        items.push(tail.to_string());
    }
    items
}

pub fn is_inert_gas_condition(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    for tok in tokens {
        if matches!(
            tok,
            "n2" | "ar" | "nitrogen" | "argon" | "inert" | "degassed" | "schlenk"
        ) {
            return true;
        }
    }
    lower.contains("n₂") || lower.contains("under argon") || lower.contains("under nitrogen")
}

fn molecule_bbox(mol: &AnalytMol) -> CanvasBox {
    if mol.atoms.is_empty() {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for a in &mol.atoms {
        min_x = min_x.min(a.x);
        min_y = min_y.min(a.y);
        max_x = max_x.max(a.x);
        max_y = max_y.max(a.y);
    }
    [min_x, min_y, max_x, max_y]
}

fn box_center(b: CanvasBox) -> (f64, f64) {
    (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
}

fn classify_point_relative_to_arrow(pt: (f64, f64), arrow: &ReactionArrow) -> (ReactionRole, f64) {
    let dx = arrow.to.0 - arrow.from.0;
    let dy = arrow.to.1 - arrow.from.1;
    let len = dx.hypot(dy).max(1e-6);
    let ux = dx / len;
    let uy = dy / len;
    // Perpendicular upward normal (screen/math coords: smaller y is typically "above" in canvas).
    let rx = pt.0 - arrow.from.0;
    let ry = pt.1 - arrow.from.1;
    let along = rx * ux + ry * uy;
    let perp = -rx * uy + ry * ux;

    let dist = if along < 0.0 {
        along.hypot(perp)
    } else if along > len {
        (along - len).hypot(perp)
    } else {
        perp.abs()
    };

    let role = if along < 0.0 {
        ReactionRole::Reactant
    } else if along > len {
        ReactionRole::Product
    } else if perp >= 0.0 {
        ReactionRole::ReagentAbove
    } else {
        ReactionRole::ReagentBelow
    };
    (role, dist)
}

pub fn perceive_reaction_canvas(
    molecules: &[AnalytMol],
    captions: &[ReactionCaption],
    arrows: &[ReactionArrow],
) -> Vec<PerceivedReactionStep> {
    if arrows.is_empty() {
        return Vec::new();
    }
    let mut steps: Vec<PerceivedReactionStep> = arrows
        .iter()
        .map(|a| PerceivedReactionStep {
            arrow_id: a.id,
            reactants: Vec::new(),
            reagents_above: Vec::new(),
            reagents_below: Vec::new(),
            condition_texts: Vec::new(),
            products: Vec::new(),
        })
        .collect();

    // Assign each molecule to its nearest arrow.
    let mut mol_boxes = Vec::with_capacity(molecules.len());
    for (idx, mol) in molecules.iter().enumerate() {
        let bbox = molecule_bbox(mol);
        mol_boxes.push(bbox);
        let center = box_center(bbox);
        let (counts, _) = element_counts_of_mol(mol);
        let formula = hill_formula(&counts);
        let mw = molecular_weight(&counts).unwrap_or(0.0);

        let mut best_step = 0usize;
        let mut best_role = ReactionRole::Reactant;
        let mut best_dist = f64::INFINITY;
        for (si, arrow) in arrows.iter().enumerate() {
            let (role, dist) = classify_point_relative_to_arrow(center, arrow);
            if dist < best_dist {
                best_dist = dist;
                best_step = si;
                best_role = role;
            }
        }
        let pm = PerceivedMolecule {
            mol_index: idx,
            role: best_role,
            formula,
            mw,
            bbox,
            attached_yield_percent: None,
        };
        match best_role {
            ReactionRole::Reactant => steps[best_step].reactants.push(pm),
            ReactionRole::ReagentAbove => steps[best_step].reagents_above.push(pm),
            ReactionRole::ReagentBelow => steps[best_step].reagents_below.push(pm),
            ReactionRole::Product => steps[best_step].products.push(pm),
        }
    }

    // Assign captions either to pinned arrow or nearest arrow / nearest product (for yields).
    for cap in captions {
        let center = box_center(cap.bbox);
        if let Some((arrow_id, is_above)) = cap.pinned_on_arrow {
            if let Some(step) = steps.iter_mut().find(|s| s.arrow_id == arrow_id) {
                step.condition_texts.push(PerceivedConditionText {
                    caption_id: cap.id,
                    role: if is_above {
                        ReactionRole::ReagentAbove
                    } else {
                        ReactionRole::ReagentBelow
                    },
                    raw_text: cap.text.clone(),
                    items: split_condition_items(&cap.text),
                    is_inert_atmosphere: is_inert_gas_condition(&cap.text),
                });
            }
            continue;
        }
        if let Some(pct) = parse_yield_caption(&cap.text) {
            // Attach to nearest product molecule across all steps.
            let mut best: Option<(usize, usize, f64)> = None;
            for (si, step) in steps.iter().enumerate() {
                for (pi, prod) in step.products.iter().enumerate() {
                    let pc = box_center(prod.bbox);
                    let d = (center.0 - pc.0).hypot(center.1 - pc.1);
                    if best.is_none_or(|(_, _, bd)| d < bd) {
                        best = Some((si, pi, d));
                    }
                }
            }
            if let Some((si, pi, _)) = best {
                steps[si].products[pi].attached_yield_percent = Some(pct);
                continue;
            }
        }
        let mut best_step = 0usize;
        let mut best_role = ReactionRole::ReagentAbove;
        let mut best_dist = f64::INFINITY;
        for (si, arrow) in arrows.iter().enumerate() {
            let (role, dist) = classify_point_relative_to_arrow(center, arrow);
            if dist < best_dist {
                best_dist = dist;
                best_step = si;
                best_role = role;
            }
        }
        steps[best_step]
            .condition_texts
            .push(PerceivedConditionText {
                caption_id: cap.id,
                role: best_role,
                raw_text: cap.text.clone(),
                items: split_condition_items(&cap.text),
                is_inert_atmosphere: is_inert_gas_condition(&cap.text),
            });
    }

    steps
}

pub fn check_reaction_balance(
    reactants: &[(&AnalytMol, usize)],
    products: &[(&AnalytMol, usize)],
) -> AtomBalanceReport {
    let mut r_counts: ElementCounts = BTreeMap::new();
    let mut p_counts: ElementCounts = BTreeMap::new();

    for &(mol, coeff) in reactants {
        let (counts, _) = element_counts_of_mol(mol);
        for (el, cnt) in counts {
            *r_counts.entry(el).or_insert(0) += cnt * coeff;
        }
    }
    for &(mol, coeff) in products {
        let (counts, _) = element_counts_of_mol(mol);
        for (el, cnt) in counts {
            *p_counts.entry(el).or_insert(0) += cnt * coeff;
        }
    }

    let mut delta_counts: BTreeMap<String, isize> = BTreeMap::new();
    let mut balanced = true;
    let mut all_keys: Vec<String> = r_counts.keys().cloned().collect();
    for k in p_counts.keys() {
        if !all_keys.contains(k) {
            all_keys.push(k.clone());
        }
    }
    all_keys.sort();

    let mut pos_counts: ElementCounts = BTreeMap::new();
    let mut neg_counts: ElementCounts = BTreeMap::new();
    for k in all_keys {
        let rc = r_counts.get(&k).copied().unwrap_or(0) as isize;
        let pc = p_counts.get(&k).copied().unwrap_or(0) as isize;
        let d = pc - rc;
        if d != 0 {
            balanced = false;
            delta_counts.insert(k.clone(), d);
            if d > 0 {
                pos_counts.insert(k, d as usize);
            } else {
                neg_counts.insert(k, (-d) as usize);
            }
        }
    }

    let summary = if balanced {
        "Balanced".to_string()
    } else {
        let mut parts = Vec::new();
        if !pos_counts.is_empty() {
            parts.push(format!("+{}", hill_formula(&pos_counts)));
        }
        if !neg_counts.is_empty() {
            parts.push(format!("-{}", hill_formula(&neg_counts)));
        }
        parts.join(", ")
    };

    AtomBalanceReport {
        balanced,
        reactant_counts: r_counts,
        product_counts: p_counts,
        delta_counts,
        summary,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StoichField {
    Mass,
    Moles,
    Equiv,
    Volume,
    Density,
    Molarity,
    Purity,
    Measured,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StoichTypedInput {
    pub mass_g: Option<f64>,
    pub moles: Option<f64>,
    pub equiv: Option<f64>,
    pub volume_ml: Option<f64>,
    pub density_g_ml: Option<f64>,
    pub molarity_m: Option<f64>,
    pub purity_fraction: Option<f64>,
    pub measured_mass_g: Option<f64>,
}

impl StoichTypedInput {
    pub fn with_mass_mg(mut self, mg: f64) -> Self {
        self.mass_g = Some(mg * 1e-3);
        self
    }

    pub fn with_mass_g(mut self, g: f64) -> Self {
        self.mass_g = Some(g);
        self
    }

    pub fn with_mmol(mut self, mmol: f64) -> Self {
        self.moles = Some(mmol * 1e-3);
        self
    }

    pub fn with_equiv(mut self, eq: f64) -> Self {
        self.equiv = Some(eq);
        self
    }

    pub fn with_volume_ul(mut self, ul: f64) -> Self {
        self.volume_ml = Some(ul * 1e-3);
        self
    }

    pub fn with_volume_ml(mut self, ml: f64) -> Self {
        self.volume_ml = Some(ml);
        self
    }

    pub fn with_density(mut self, g_per_ml: f64) -> Self {
        self.density_g_ml = Some(g_per_ml);
        self
    }

    pub fn with_molarity(mut self, molar: f64) -> Self {
        self.molarity_m = Some(molar);
        self
    }

    pub fn with_purity_percent(mut self, pct: f64) -> Self {
        self.purity_fraction = Some((pct / 100.0).clamp(1e-9, 1.0));
        self
    }

    pub fn with_actual_mass_mg(mut self, mg: f64) -> Self {
        self.measured_mass_g = Some(mg * 1e-3);
        self
    }

    pub fn with_actual_mass_g(mut self, g: f64) -> Self {
        self.measured_mass_g = Some(g);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoichComponent {
    pub key: String,
    pub name: String,
    pub formula: String,
    pub mw: f64,
    pub is_product: bool,
    pub can_be_limiting: bool,
    pub stoich_coeff: f64,
    pub typed: StoichTypedInput,
}

impl StoichComponent {
    pub fn from_mol(key: &str, name: &str, mol: &AnalytMol, is_product: bool) -> Self {
        let (counts, _) = element_counts_of_mol(mol);
        let formula = hill_formula(&counts);
        let mw = molecular_weight(&counts).unwrap_or(0.0);
        Self {
            key: key.to_string(),
            name: name.to_string(),
            formula,
            mw,
            is_product,
            can_be_limiting: !is_product,
            stoich_coeff: 1.0,
            typed: StoichTypedInput::default(),
        }
    }

    pub fn from_formula(key: &str, formula_text: &str, is_product: bool) -> Option<Self> {
        let counts = parse_formula_counts(formula_text).ok()?;
        let mw = molecular_weight(&counts)?;
        let formula = hill_formula(&counts);
        Some(Self {
            key: key.to_string(),
            name: formula_text.trim().to_string(),
            formula,
            mw,
            is_product,
            can_be_limiting: !is_product,
            stoich_coeff: 1.0,
            typed: StoichTypedInput::default(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoichSolvedRow {
    pub key: String,
    pub name: String,
    pub formula: String,
    pub mw: f64,
    pub is_product: bool,
    pub is_limiting: bool,
    pub purity_fraction: f64,
    pub density_g_ml: Option<f64>,
    pub molarity_m: Option<f64>,
    pub equiv: Option<f64>,
    pub moles: Option<f64>,
    pub mmol: Option<f64>,
    pub mass_g: Option<f64>,
    pub mass_mg: Option<f64>,
    pub volume_ml: Option<f64>,
    pub volume_ul: Option<f64>,
    pub theoretical_moles: Option<f64>,
    pub theoretical_mmol: Option<f64>,
    pub theoretical_mass_g: Option<f64>,
    pub theoretical_mass_mg: Option<f64>,
    pub actual_mass_g: Option<f64>,
    pub actual_mass_mg: Option<f64>,
    pub actual_moles: Option<f64>,
    pub actual_mmol: Option<f64>,
    pub yield_fraction: Option<f64>,
    pub percent_yield: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoichTableResult {
    pub limiting_key: Option<String>,
    pub reaction_scale_moles: Option<f64>,
    pub rows: Vec<StoichSolvedRow>,
}

impl StoichTableResult {
    pub fn row(&self, key: &str) -> Option<&StoichSolvedRow> {
        self.rows.iter().find(|r| r.key == key)
    }
}

pub fn solve_stoichiometry(
    components: &[StoichComponent],
    explicit_limiting: Option<&str>,
) -> StoichTableResult {
    // 1. Compute directly implied pure moles for each reactant component.
    let mut direct_moles: Vec<Option<f64>> = Vec::with_capacity(components.len());
    let mut purities: Vec<f64> = Vec::with_capacity(components.len());

    for c in components {
        let purity = c
            .typed
            .purity_fraction
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
            .clamp(1e-9, 1.0);
        purities.push(purity);
        let mw = c.mw;
        let m = if let Some(mol) = c.typed.moles.filter(|v| v.is_finite() && *v >= 0.0) {
            Some(mol)
        } else if let Some(g) = c.typed.mass_g.filter(|v| v.is_finite() && *v >= 0.0) {
            if mw > 0.0 {
                Some(g * purity / mw)
            } else {
                None
            }
        } else if let Some(vol_ml) = c.typed.volume_ml.filter(|v| v.is_finite() && *v >= 0.0) {
            if let Some(molar) = c.typed.molarity_m.filter(|v| v.is_finite() && *v > 0.0) {
                Some(vol_ml * 1e-3 * molar)
            } else if let Some(dens) = c.typed.density_g_ml.filter(|v| v.is_finite() && *v > 0.0) {
                if mw > 0.0 {
                    Some(vol_ml * dens * purity / mw)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        direct_moles.push(m);
    }

    // 2. Determine limiting reagent and reaction scale (moles per stoichiometric coefficient 1).
    let mut limiting_idx: Option<usize> = None;
    let mut scale: Option<f64> = None;

    if let Some(ek) = explicit_limiting {
        if let Some(idx) = components.iter().position(|c| c.key == ek && !c.is_product) {
            limiting_idx = Some(idx);
            let coeff = components[idx].stoich_coeff.max(1e-9);
            if let Some(m) = direct_moles[idx] {
                scale = Some(m / coeff);
            }
        }
    }

    if scale.is_none() {
        let mut best: Option<(usize, f64)> = None;
        for (idx, c) in components.iter().enumerate() {
            if c.is_product || !c.can_be_limiting {
                continue;
            }
            if let Some(m) = direct_moles[idx] {
                let coeff = c.stoich_coeff.max(1e-9);
                let s = m / coeff;
                if best.is_none_or(|(_, bs)| s < bs) {
                    best = Some((idx, s));
                }
            }
        }
        if let Some((idx, s)) = best {
            limiting_idx = Some(idx);
            scale = Some(s);
        }
    }

    let limiting_key = limiting_idx.map(|i| components[i].key.clone());

    // 3. Solve every row.
    let mut rows = Vec::with_capacity(components.len());
    for (idx, c) in components.iter().enumerate() {
        let purity = purities[idx];
        let coeff = c.stoich_coeff.max(1e-9);
        let is_limiting = limiting_idx == Some(idx);

        if c.is_product {
            let theo_moles = scale.map(|s| s * coeff);
            let theo_mass_g =
                theo_moles.and_then(|tm| if c.mw > 0.0 { Some(tm * c.mw) } else { None });
            let act_mass_g = c
                .typed
                .measured_mass_g
                .filter(|v| v.is_finite() && *v >= 0.0);
            let act_moles = act_mass_g.and_then(|ag| {
                if c.mw > 0.0 {
                    Some(ag * purity / c.mw)
                } else {
                    None
                }
            });
            let yield_fraction = match (act_moles, theo_moles) {
                (Some(am), Some(tm)) if tm > 0.0 => Some(am / tm),
                _ => None,
            };
            rows.push(StoichSolvedRow {
                key: c.key.clone(),
                name: c.name.clone(),
                formula: c.formula.clone(),
                mw: c.mw,
                is_product: true,
                is_limiting: false,
                purity_fraction: purity,
                density_g_ml: c.typed.density_g_ml,
                molarity_m: c.typed.molarity_m,
                equiv: Some(coeff),
                moles: act_moles.or(theo_moles),
                mmol: act_moles.or(theo_moles).map(|m| m * 1e3),
                mass_g: act_mass_g.or(theo_mass_g),
                mass_mg: act_mass_g.or(theo_mass_g).map(|g| g * 1e3),
                volume_ml: None,
                volume_ul: None,
                theoretical_moles: theo_moles,
                theoretical_mmol: theo_moles.map(|m| m * 1e3),
                theoretical_mass_g: theo_mass_g,
                theoretical_mass_mg: theo_mass_g.map(|g| g * 1e3),
                actual_mass_g: act_mass_g,
                actual_mass_mg: act_mass_g.map(|g| g * 1e3),
                actual_moles: act_moles,
                actual_mmol: act_moles.map(|m| m * 1e3),
                yield_fraction,
                percent_yield: yield_fraction.map(|yf| yf * 100.0),
            });
        } else {
            let moles = direct_moles[idx]
                .or_else(|| scale.and_then(|s| c.typed.equiv.map(|eq| s * eq)))
                .or_else(|| scale.map(|s| s * coeff));
            let equiv = match (moles, scale) {
                (Some(m), Some(s)) if s > 0.0 => Some(m / s),
                _ => c.typed.equiv,
            };
            let mass_g = c.typed.mass_g.or_else(|| {
                moles.and_then(|m| {
                    if c.mw > 0.0 {
                        Some(m * c.mw / purity)
                    } else {
                        None
                    }
                })
            });
            let volume_ml = c.typed.volume_ml.or_else(|| {
                if let (Some(m), Some(molar)) = (moles, c.typed.molarity_m.filter(|v| *v > 0.0)) {
                    Some(m / molar * 1e3)
                } else if let (Some(g), Some(dens)) =
                    (mass_g, c.typed.density_g_ml.filter(|v| *v > 0.0))
                {
                    Some(g / dens)
                } else {
                    None
                }
            });
            rows.push(StoichSolvedRow {
                key: c.key.clone(),
                name: c.name.clone(),
                formula: c.formula.clone(),
                mw: c.mw,
                is_product: false,
                is_limiting,
                purity_fraction: purity,
                density_g_ml: c.typed.density_g_ml,
                molarity_m: c.typed.molarity_m,
                equiv,
                moles,
                mmol: moles.map(|m| m * 1e3),
                mass_g,
                mass_mg: mass_g.map(|g| g * 1e3),
                volume_ml,
                volume_ul: volume_ml.map(|v| v * 1e3),
                theoretical_moles: None,
                theoretical_mmol: None,
                theoretical_mass_g: None,
                theoretical_mass_mg: None,
                actual_mass_g: None,
                actual_mass_mg: None,
                actual_moles: None,
                actual_mmol: None,
                yield_fraction: None,
                percent_yield: None,
            });
        }
    }

    StoichTableResult {
        limiting_key,
        reaction_scale_moles: scale,
        rows,
    }
}

pub fn parse_stoich_amount(text: &str, field: StoichField) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_idx = trimmed
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(trimmed.len());
    let num_str = trimmed[..split_idx].trim();
    let unit = trimmed[split_idx..].trim().to_ascii_lowercase();
    let val = num_str.parse::<f64>().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let converted = match field {
        StoichField::Mass | StoichField::Measured => match unit.as_str() {
            "" | "mg" => val * 1e-3,
            "g" => val,
            "kg" => val * 1e3,
            "ug" | "µg" | "mcg" => val * 1e-6,
            _ => return None,
        },
        StoichField::Moles => match unit.as_str() {
            "" | "mmol" => val * 1e-3,
            "mol" => val,
            "umol" | "µmol" => val * 1e-6,
            "nmol" => val * 1e-9,
            _ => return None,
        },
        StoichField::Equiv => match unit.as_str() {
            "" | "eq" | "equiv" | "equiv." | "equivalents" => val,
            _ => return None,
        },
        StoichField::Volume => match unit.as_str() {
            "" | "ml" => val,
            "ul" | "µl" => val * 1e-3,
            "l" => val * 1e3,
            _ => return None,
        },
        StoichField::Density => match unit.as_str() {
            "" | "g/ml" | "g/cm3" | "g/cm³" => val,
            _ => return None,
        },
        StoichField::Molarity => match unit.as_str() {
            "" | "m" => val,
            "mm" => val * 1e-3,
            "um" | "µm" => val * 1e-6,
            _ => return None,
        },
        StoichField::Purity => {
            if unit == "%" {
                val / 100.0
            } else if unit.is_empty() {
                if val > 1.0 {
                    val / 100.0
                } else {
                    val
                }
            } else {
                return None;
            }
        }
    };
    Some(converted)
}

pub fn format_stoich_amount(value: f64, field: StoichField) -> String {
    if !value.is_finite() {
        return String::new();
    }
    match field {
        StoichField::Mass | StoichField::Measured => {
            if value >= 1.0 {
                format!("{value:.3} g")
            } else {
                let s = format!("{:.2}", value * 1e3);
                let trimmed = s.strip_suffix(".00").unwrap_or(&s);
                format!("{trimmed} mg")
            }
        }
        StoichField::Moles => {
            if value >= 1.0 {
                format!("{value:.3} mol")
            } else {
                format!("{:.3} mmol", value * 1e3)
            }
        }
        StoichField::Equiv => format!("{value:.2} eq"),
        StoichField::Volume => {
            if value >= 1.0 {
                format!("{value:.2} mL")
            } else {
                format!("{:.1} uL", value * 1e3)
            }
        }
        StoichField::Density => format!("{value:.3} g/mL"),
        StoichField::Molarity => format!("{value:.3} M"),
        StoichField::Purity => format!("{:.1}%", value * 100.0),
    }
}

pub fn formula_molar_mass(text: &str) -> Option<f64> {
    let counts = parse_formula_counts(text).ok()?;
    molecular_weight(&counts)
}
