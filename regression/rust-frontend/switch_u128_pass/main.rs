fn class(x: u128) -> u8 {
    match x {
        0 => 0,
        0x1_0000_0000_0000_0000 => 1,
        0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff => 2,
        _ => 3,
    }
}

fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x > u64::MAX as u128);
    let r = class(x);
    assert!(r != 0);
    if x == 0x1_0000_0000_0000_0000 {
        assert!(r == 1);
    } else if x == u128::MAX {
        assert!(r == 2);
    } else {
        assert!(r == 3);
    }
    assert!(class(0) == 0);
    assert!(class(1u128 << 64) == 1);
    assert!(class(1) == 3);
}
