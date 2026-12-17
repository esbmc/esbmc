fn class(x: i128) -> u8 {
    match x {
        i128::MIN => 0,
        -0x1_0000_0000_0000_0000 => 1,
        0x1_0000_0000_0000_0000 => 2,
        i128::MAX => 3,
        _ => 4,
    }
}

fn main() {
    let x = esbmc::any_i128();
    let r = class(x);
    if x == i128::MIN {
        assert!(r == 0);
    } else if x == i128::MAX {
        assert!(r == 3);
    } else if r == 1 {
        assert!(x == -(1i128 << 64));
    } else if r == 2 {
        assert!(x == 1i128 << 64);
    } else {
        assert!(r == 4);
    }
    assert!(class(-1) == 4 && class(0) == 4);
}
