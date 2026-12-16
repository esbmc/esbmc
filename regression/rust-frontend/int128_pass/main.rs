fn main() {
    let x = esbmc::any_u64();
    esbmc::assume(x > 0);
    let y: u128 = (x as u128) << 64 | 5;
    assert!(y > u64::MAX as u128);
    assert!((y >> 64) as u64 == x);
    assert!(y as u64 == 5);
    let c: u128 = 0xFFFF_FFFF_FFFF_FFFF_0000_0000_0000_0001;
    assert!(c as u64 == 1);
    assert!((c >> 64) as u64 == u64::MAX);
    let n: i128 = -170141183460469231731687303715884105728;
    assert!(n == i128::MIN);
    let z = esbmc::any_i64();
    assert!(((z as i128) as i64) == z);
    assert!(u128::MAX.wrapping_add(1) == 0);
    let w = esbmc::any_u128();
    assert!(w >> 0 == w);
    assert!(w.leading_zeros() <= 128);
}
