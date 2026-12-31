use std::rc::Rc;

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
    let raw = Rc::into_raw(Rc::new(side));
    let rc = unsafe { Rc::from_raw(raw) };
    let least = match *rc {
        Side::Left(p) => *p,
        Side::Right(p) => *p,
    };
    assert!(least <= 9);
}
