#[derive(Clone, Copy, PartialEq)]
#[repr(i128)]
enum Signed {
    Min = i128::MIN,
    Neg = -1,
    Zero = 0,
    High = 1 << 100,
    Max = i128::MAX,
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u128)]
enum Unsigned {
    Low = 5,
    High = 1 << 100,
    Max = u128::MAX,
}

fn pick(n: u8) -> Signed {
    match n {
        0 => Signed::Min,
        1 => Signed::Neg,
        2 => Signed::Zero,
        3 => Signed::High,
        _ => Signed::Max,
    }
}

fn main() {
    let n = esbmc::any_u8();
    let s = pick(n);
    let v = s as i128;
    match s {
        Signed::Min => assert!(v == i128::MIN && n == 0),
        Signed::Neg => assert!(v == -1 && n == 1),
        Signed::Zero => assert!(v == 0 && n == 2),
        Signed::High => assert!(v == 1i128 << 100 && n == 3),
        Signed::Max => assert!(v == i128::MAX && n >= 4),
    }
    assert!((Signed::High as i128) >> 64 == 1 << 36);
    assert!(Signed::Min != Signed::Max);

    let m = esbmc::any_bool();
    let u = if m { Unsigned::Max } else { Unsigned::High };
    assert!((u as u128 == u128::MAX) == m);
    assert!(Unsigned::Low as u128 == 5);

    let o = if m { Some(Signed::Max) } else { None };
    assert!(o.is_some() == m);
    assert!(o == Some(Signed::Max) || !m);
    assert!(o != Some(Signed::Min));
}
