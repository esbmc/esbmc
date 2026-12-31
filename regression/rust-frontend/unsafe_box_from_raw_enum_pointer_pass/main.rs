enum Side<'a> {
    Left(&'a u8),
    Right(&'a u8),
}

fn main() {
    let x = esbmc::any_u8();
    let side = if x < 9 {
        Side::Left(&x)
    } else {
        Side::Right(&9)
    };
    let raw = Box::into_raw(Box::new(side));
    let boxed = unsafe { Box::from_raw(raw) };
    let least = match *boxed {
        Side::Left(p) => *p,
        Side::Right(p) => *p,
    };
    assert!(least <= 9);
}
