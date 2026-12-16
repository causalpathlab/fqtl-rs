use super::*;

#[test]
fn chi2_2df_to_z_matches_normal_quantiles() {
    assert_eq!(chi2_2df_to_z(0.0), 0.0);
    // 2 df: p = exp(-t/2); p = 0.05 is |z| = 1.959964
    assert!((chi2_2df_to_z(-2.0 * 0.05f64.ln()) - 1.959964).abs() < 1e-6);
    // far tail: finite, increasing, close to sqrt(t) for large t
    let (a, b) = (chi2_2df_to_z(4_000.0), chi2_2df_to_z(5_000.0));
    assert!(a.is_finite() && b > a, "{a} {b}");
    assert!((b - 5_000f64.sqrt()).abs() < 0.2, "{b}");
}

#[test]
fn chi2_2df_to_z_is_continuous_and_increasing_in_the_far_tail() {
    // the switch to the asymptotic quantile is at ln P = -700, t ~ 1398.6
    let ts: Vec<f64> = (0..400).map(|k| 1_380.0 + 0.1 * k as f64).collect();
    let z: Vec<f64> = ts.iter().map(|&t| chi2_2df_to_z(t)).collect();
    for w in z.windows(2) {
        assert!(w[1] > w[0], "not increasing: {} -> {}", w[0], w[1]);
        assert!(w[1] - w[0] < 1e-2, "jump: {} -> {}", w[0], w[1]);
    }
}

#[test]
fn t_to_z_matches_students_t_tails() {
    // scipy: norm.isf(t.sf(t, df))
    for (t, df, want) in [
        (2.0, 10.0, 1.790409932268829),
        (4.0, 30.0, 3.552323126199353),
        (-6.0, 25.0, -4.678818457227241),
    ] {
        let z = t_to_z(t, df);
        assert!((z - want).abs() < 1e-6, "t {t} df {df}: {z} vs {want}");
    }
    assert_eq!(t_to_z(-3.5, f64::INFINITY), -3.5);
}

#[test]
fn t_to_z_is_exact_where_the_tail_underflows() {
    // mpmath, 60 digits; P(T > t) is below f64's range from the third on
    for (t, df, want) in [
        (20.0, 60.0, 11.0166093328872),
        (46.0, 2000.0, 37.98855173511913),
        (47.0, 2000.0, 38.57209857973281),
        (60.0, 1000.0, 39.05622455965022),
        (200.0, 1000.0, 60.92811954482677),
        (50.0, 100_000.0, 49.69153789295321),
    ] {
        let z = t_to_z(t, df);
        assert!((z - want).abs() < 1e-6, "t {t} df {df}: {z} vs {want}");
    }
}

#[test]
fn t_to_z_is_continuous_and_increasing_in_the_far_tail() {
    let z: Vec<f64> = (0..400)
        .map(|k| t_to_z(45.0 + 0.01 * f64::from(k), 2000.0))
        .collect();
    for w in z.windows(2) {
        assert!(w[1] > w[0], "not increasing: {} -> {}", w[0], w[1]);
        assert!(w[1] - w[0] < 1e-2, "jump: {} -> {}", w[0], w[1]);
    }
}
