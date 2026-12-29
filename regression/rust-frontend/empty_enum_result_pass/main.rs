enum Empty {}

fn next(x: u8) -> Result<u8, Empty> {
    Ok(x.wrapping_add(1))
}

fn pick(r: &Result<u8, Empty>) -> u8 {
    match r {
        Ok(v) => *v,
        Err(e) => match *e {},
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 255);
    let none: Option<Empty> = None;
    assert!(none.is_none());
    let pair: (Option<Empty>, u8) = (None, x);
    assert!(matches!(pair.0, None) && pair.1 == x);
    let r = next(x);
    assert!(pick(&r) == x + 1);
    match r {
        Ok(v) => assert!(v != 0),
        Err(e) => match e {},
    }
}
