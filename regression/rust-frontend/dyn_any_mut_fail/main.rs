// A write through `downcast_mut` reaches the original object.
use std::any::Any;

fn clear(value: &mut dyn Any) {
    if let Some(v) = value.downcast_mut::<i8>() {
        *v = 0;
    }
}

fn main() {
    let x = esbmc::any_i8();
    let mut signed = x;
    let mut unsigned = x as u8;
    clear(&mut unsigned);
    assert!(unsigned == x as u8);
    clear(&mut signed);
    assert!(signed == x);
}
