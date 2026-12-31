use std::sync::Arc;

enum Side<'a> {
    Left(&'a u8),
    Right(&'a u8),
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let side = if x < y {
        Side::Left(&x)
    } else {
        Side::Right(&y)
    };
    let arc = Arc::new(side);
    let weak = Arc::downgrade(&arc);
    let least = match *arc {
        Side::Left(p) | Side::Right(p) => *p,
    };
    drop(arc);
    assert!(weak.upgrade().is_none());
    assert!(least <= x && least <= y);
}
