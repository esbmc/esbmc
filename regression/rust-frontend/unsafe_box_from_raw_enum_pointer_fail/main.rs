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
    drop(unsafe { Box::from_raw(raw.cast_mut()) });
}
