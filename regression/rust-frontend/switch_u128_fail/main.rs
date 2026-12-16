fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x > u64::MAX as u128);
    let r = match x {
        0x1_0000_0000_0000_0000 => 1u8,
        _ => 0,
    };
    assert!(r == 0);
}
