//! Operazioni elementari, senza riferimenti al modello.

/// Prodotto matrice-vettore. `matrix` è in ordine riga per riga, con righe
/// lunghe quanto `input`: l'uscita ha una componente per riga.
pub fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// log(1 + e^x) senza overflow: per x grande e^x diventerebbe infinito.
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_matches_definition_and_stays_finite() {
        for x in [-30.0_f32, -2.0, 0.0, 0.5, 3.0] {
            assert!((softplus(x) - (1.0 + x.exp()).ln()).abs() < 1e-6);
        }
        assert_eq!(softplus(1000.0), 1000.0); // la formula diretta darebbe inf
    }
}
