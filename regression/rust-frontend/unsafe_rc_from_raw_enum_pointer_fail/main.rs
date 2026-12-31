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
    let raw = Box::into_raw(Box::new(side));
    drop(unsafe { Rc::from_raw(raw) });
}
