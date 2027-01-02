fn scale(v: &mut [f64; 3], k: f64) {
    v[0] *= k;
    v[1] *= k;
    v[2] *= k;
}

fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x >= 1.0 && x <= 2.0);
    let y = x * 2.0;
    assert!(y >= 2.0 && y <= 4.0);
    assert!(x + 0.5 > x);
    assert!(x / x == 1.0);
    assert!(x - x == 0.0);
    assert!(-x < 0.0);

    let z = esbmc::any_f64();
    assert!(!(z < z));
    assert!(z == z || z != z);
    if z == z {
        assert!(z <= z && z >= z);
    }
    assert!(-0.0f64 == 0.0);
    assert!(1.0f64 / 0.0 > f64::MAX);
    assert!(0.1f64 + 0.2 != 0.3);

    let mut v = [0.5, -1.25, 3.0];
    scale(&mut v, 2.0);
    assert!(v[0] == 1.0 && v[1] == -2.5 && v[2] == 6.0);
    let p = (x, z);
    assert!(p.0 == x);
}
