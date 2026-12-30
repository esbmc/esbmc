fn main() {
    let (a, b) = (esbmc::any_u64(), esbmc::any_u64());
    let (v, carry) = a.carrying_add(b, true);
    assert!(v as u128 + ((carry as u128) << 64) == a as u128 + b as u128);
}
