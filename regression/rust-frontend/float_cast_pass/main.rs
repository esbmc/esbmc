fn main() {
    let x = esbmc::any_f32();
    let u = x as u8;
    if x != x || x < 1.0 {
        assert!(u == 0);
    }
    if x >= 255.0 {
        assert!(u == 255);
    }
    if x >= 0.0 && x < 255.0 {
        assert!(u as f32 <= x && x < u as f32 + 1.0);
    }
    let s = x as i8;
    if x <= -128.0 {
        assert!(s == -128);
    }
    if x >= 127.0 {
        assert!(s == 127);
    }
    if x > -1.0 && x < 1.0 {
        assert!(s == 0);
    }

    let d = esbmc::any_f64();
    let w = d as i64;
    if d >= 9223372036854775807.0 {
        assert!(w == i64::MAX);
    }
    if d != d {
        assert!(w == 0 && d as f32 != d as f32);
    }

    let n = esbmc::any_u32();
    let f = n as f32;
    let back = f as u64;
    let n = n as u64;
    assert!(if back > n { back - n <= 128 } else { n - back <= 128 });
    let r = (16777217u32 as f32) as u32;
    assert!(r == 16777216);
    let h = 0.1f64 as f32;
    assert!(h as f64 != 0.1 && h == 0.1f32);
    let i = -7i16;
    assert!(i as f64 == -7.0);
}
