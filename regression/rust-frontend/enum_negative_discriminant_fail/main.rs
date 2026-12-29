#[repr(i8)]
#[derive(Clone, Copy)]
enum Sign {
    Min = -128,
    Neg = -1,
    Pos = 5,
}

fn main() {
    let x = esbmc::any_u8();
    let s = if x < 10 { Sign::Min } else if x < 20 { Sign::Neg } else { Sign::Pos };
    let v = s as i16;
    assert!(v == -128 || v == -1 || v == 5);
    match s {
        Sign::Neg => assert!(v < 0 && x >= 10),
        _ => {}
    }
    assert!(v != -128);
}
