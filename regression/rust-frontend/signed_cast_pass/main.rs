fn main() {
    let x = esbmc::any_i8();
    assert!(x as i16 >= -128 && x as i16 <= 127);
    assert!(x >= 0 || x as u8 >= 128);
    assert!((x as u8) as i8 == x);
    assert!(-1i8 as u8 == 255 && 200u8 as i8 == -56);
    assert!(-1i8 < 0 && i64::MIN < -1);
    let w = esbmc::any_i64();
    assert!((w as i32) as i64 == w || w < -2147483648 || w > 2147483647);
    let u = esbmc::any_usize();
    assert!(u as isize >= 0 || u > 9223372036854775807);
}
