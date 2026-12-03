//! The fitted directions: the mean and median of the pairs' differences,
//! Fisher's discriminant, the principal component, and a logistic fit.

use super::*;

pub(super) fn mean_difference(positive: &[Vec<f32>], negative: &[Vec<f32>]) -> Vec<f32> {
    let mut direction: Vec<f32> = vec![Default::default(); positive[0].len()];
    let scale = 1f32 / positive.len() as f32;
    for (pos, neg) in positive.iter().zip(negative) {
        for ((value, pos), neg) in direction.iter_mut().zip(pos).zip(neg) {
            *value += (pos - neg) * scale;
        }
    }
    direction
}

/// The element-wise median of the per-pair differences: the middle value of
/// each coordinate, the mean of the two middle ones for an even count.
pub(super) fn median_difference(positive: &[Vec<f32>], negative: &[Vec<f32>]) -> Vec<f32> {
    let width = positive[0].len();
    let mut column: Vec<f32> = Vec::with_capacity(positive.len());
    (0..width)
        .map(|coordinate| {
            column.clear();
            column.extend(positive.iter().zip(negative).map(|(pos, neg)| pos[coordinate] - neg[coordinate]));
            column.sort_by(f32::total_cmp);
            let middle = column.len() / 2;
            if column.len() % 2 == 1 {
                column[middle]
            } else {
                (column[middle - 1] + column[middle]) / 2.0
            }
        })
        .collect()
}

/// Fisher's discriminant `(S + shrinkage · I)⁻¹ (μ₊ − μ₋)`, `S` the
/// within-side covariance pooled over both sides around their own means.
/// `S` is never formed — on a residual stream thousands wide it would not
/// fit — and the system is solved by conjugate gradients, each product with
/// `S` read from the centred reads, in f64. Conjugate gradients on a
/// symmetric positive definite system reach the solution in at most its
/// width of steps; they stop sooner once the residual is below f64's
/// resolution of the right-hand side.
pub(super) fn lda_direction(positive: &[Vec<f32>], negative: &[Vec<f32>], shrinkage: f64) -> Vec<f32> {
    let width = positive[0].len();
    let mean = |rows: &[Vec<f32>]| -> Vec<f64> {
        let mut mean = vec![0f64; width];
        for row in rows {
            mean.iter_mut().zip(row).for_each(|(sum, value)| *sum += f64::from(*value));
        }
        let count = rows.len() as f64;
        mean.iter_mut().for_each(|sum| *sum /= count);
        mean
    };
    let (positive_mean, negative_mean) = (mean(positive), mean(negative));
    let centred: Vec<Vec<f64>> = positive
        .iter()
        .map(|row| (row, &positive_mean))
        .chain(negative.iter().map(|row| (row, &negative_mean)))
        .map(|(row, mean)| row.iter().zip(mean).map(|(value, mean)| f64::from(*value) - mean).collect())
        .collect();
    let count = centred.len() as f64;
    let product = |vector: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = vector.iter().map(|value| value * shrinkage).collect();
        for row in &centred {
            let along: f64 = row.iter().zip(vector).map(|(a, b)| a * b).sum::<f64>() / count;
            out.iter_mut().zip(row).for_each(|(out, value)| *out += along * value);
        }
        out
    };
    let target: Vec<f64> = positive_mean.iter().zip(&negative_mean).map(|(pos, neg)| pos - neg).collect();
    let dot64 = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>();
    let floor = f64::EPSILON * dot64(&target, &target).sqrt();
    let mut solution = vec![0f64; width];
    let mut residual = target.clone();
    let mut search = residual.clone();
    let mut size = dot64(&residual, &residual);
    for _ in 0..width {
        if size.sqrt() <= floor {
            break;
        }
        let moved = product(&search);
        let curvature = dot64(&search, &moved);
        if !(curvature.is_finite() && curvature > 0.0) {
            break;
        }
        let step = size / curvature;
        solution.iter_mut().zip(&search).for_each(|(value, direction)| *value += step * direction);
        residual.iter_mut().zip(&moved).for_each(|(value, moved)| *value -= step * moved);
        let next = dot64(&residual, &residual);
        let turn = next / size;
        search.iter_mut().zip(&residual).for_each(|(direction, residual)| *direction = residual + turn * *direction);
        size = next;
    }
    solution.into_iter().map(|value| value as f32).collect()
}

pub(super) fn pca_direction(positive: &[Vec<f32>], negative: &[Vec<f32>], iterations: usize) -> Vec<f32> {
    let differences: Vec<Vec<f32>> = positive
        .iter()
        .zip(negative)
        .map(|(pos, neg)| pos.iter().zip(neg).map(|(p, n)| p - n).collect())
        .collect();
    let mean = mean_rows(&differences);
    let centered: Vec<Vec<f32>> = differences
        .iter()
        .map(|row| {
            row.iter()
                .zip(&mean)
                .map(|(value, mean)| value - mean)
                .collect()
        })
        .collect();
    let mut vector = normalize_or_basis(mean.clone());
    for _ in 0..iterations {
        let mut next: Vec<f32> = vec![Default::default(); vector.len()];
        for row in &centered {
            let projection = dot(row, &vector);
            for (value, component) in next.iter_mut().zip(row) {
                *value += projection * component;
            }
        }
        vector = normalize_or_basis(next);
    }
    if dot(&vector, &mean) < 0.0 {
        for value in &mut vector {
            *value = -*value;
        }
    }
    vector
}

pub(super) fn logistic_direction(
    positive: &[Vec<f32>],
    negative: &[Vec<f32>],
    iterations: usize,
    learning_rate: f32,
    l2: f32,
) -> Vec<f32> {
    let width = positive[0].len();
    let mut weights: Vec<f32> = vec![Default::default(); width];
    let count = (positive.len() + negative.len()) as f32;
    for step in 0..iterations {
        let mut gradient: Vec<f32> = vec![Default::default(); width];
        for (row, label) in positive
            .iter()
            .map(|row| (row, 1f32))
            .chain(negative.iter().map(|row| (row, 0f32)))
        {
            let prediction = sigmoid(dot(row, &weights));
            let error = prediction - label;
            for (grad, value) in gradient.iter_mut().zip(row) {
                *grad += error * value / count;
            }
        }
        let rate = learning_rate / (1.0 + step as f32 * 0.01);
        for (weight, gradient) in weights.iter_mut().zip(gradient) {
            *weight -= rate * (gradient + l2 * *weight);
        }
    }
    weights
}
