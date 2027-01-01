use super::*;

fn close(actual: &[f64], expected: &[f64], abs: f64, rel: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= abs + rel * b.abs(),
            "{i}: {a} vs {b}"
        );
    }
}

#[test]
fn degrees_and_mixed_species() -> Result<()> {
    let shape = Shape {
        species: 3,
        rows: 3,
        inputs: 3,
        outputs: 2,
        channels: 5,
    };
    let export = [14, 6, 8];
    let atoms = [8, 14, 8];
    let x: Vec<_> = (0..45).map(|i| (i % 9 - 4) as f64 / 5.0).collect();
    let bar: Vec<_> = (0..30).map(|i| (i % 7 - 3) as f64 / 3.0).collect();
    let dir: Vec<_> = (0..45).map(|i| (i % 11 - 5) as f64 / 6.0).collect();
    let weights: Vec<_> = (0..30)
        .map(|i| {
            if i % 5 == 4 {
                0.0
            } else {
                (i - 12) as f64 / 13.0
            }
        })
        .collect();
    let raw: &[&[(usize, usize, usize, f64)]] = &[
        &[(0, 0, 1, 2.0), (1, 2, 0, -0.7)],
        &[(0, 4, 0, 1.1), (0, 1, 1, 0.9), (0, 3, 0, -1.2)],
        &[
            (0, 13, 0, -0.4),
            (0, 1, 1, 0.7),
            (0, 3, 1, 0.8),
            (0, 9, 0, 0.4),
            (1, 5, 1, 0.3),
            (1, 21, 1, 0.4),
        ],
    ];
    let tensors: Vec<_> = raw
        .iter()
        .enumerate()
        .map(|(k, entries)| {
            let n = 3usize.pow(k as u32 + 1);
            let mut u = vec![0.0; 4 * n];
            for &(o, ids, p, w) in *entries {
                u[(o * n + ids) * 2 + p] = w;
            }
            u
        })
        .collect();
    for degrees in [&[1][..], &[2], &[3], &[1, 2, 3]] {
        let block: Vec<_> = degrees
            .iter()
            .map(|&d| Basis {
                degree: d,
                outputs: 2,
                params: 2,
                u: &tensors[d as usize - 1],
                weights: &weights,
            })
            .collect();
        // Traverse original, unsorted U entries; do not use the lowering's
        // structural tuples, folded coefficients, or reverse paths.
        let reference = |values: &[f64]| {
            let mut y = vec![0.0; bar.len()];
            for (r, s) in [2, 0, 2].into_iter().enumerate() {
                for &d in degrees {
                    for &(o, tuple, p, u) in raw[d as usize - 1] {
                        for c in 0..5 {
                            let mut code = tuple;
                            let mut term = u * weights[(s * 2 + p) * 5 + c];
                            for _ in 0..d {
                                term *= values[(r * 3 + code % 3) * 5 + c];
                                code /= 3;
                            }
                            y[(r * 2 + o) * 5 + c] += term;
                        }
                    }
                }
            }
            y
        };
        let plan = Product::<f64>::prepare(shape, &export, &atoms, &[&block])?;
        let mut scratch = vec![0.0; plan.scratch_len()];
        let mut y = vec![f64::NAN; bar.len()];
        let mut dx = vec![f64::NAN; x.len()];
        plan.replay(&x, Some(&bar), &mut dx, &mut scratch)?;
        plan.replay(&x, None, &mut y, &mut scratch)?;
        close(&y, &reference(&x), 1e-12, 1e-12);
        let loss = |step: f64| {
            let trial: Vec<_> = x.iter().zip(&dir).map(|(&v, &h)| v + step * h).collect();
            reference(&trial)
                .iter()
                .zip(&bar)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let fd = (loss(1e-5) - loss(-1e-5)) / 2e-5;
        close(
            &[dx.iter().zip(&dir).map(|(a, b)| a * b).sum()],
            &[fd],
            1e-8,
            1e-8,
        );
        let fp32 = Product::<f32>::prepare(shape, &export, &atoms, &[&block])?;
        let cast = |v: &[f64]| v.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let mut ws = vec![0.0; fp32.scratch_len()];
        let mut y32 = vec![0.0; y.len()];
        let mut dx32 = vec![0.0; dx.len()];
        fp32.replay(&cast(&x), None, &mut y32, &mut ws)?;
        fp32.replay(&cast(&x), Some(&cast(&bar)), &mut dx32, &mut ws)?;
        close(
            &y32.into_iter().map(f64::from).collect::<Vec<_>>(),
            &y,
            1e-5,
            1e-6,
        );
        close(
            &dx32.into_iter().map(f64::from).collect::<Vec<_>>(),
            &dx,
            1e-4,
            1e-6,
        );
    }
    Ok(())
}
