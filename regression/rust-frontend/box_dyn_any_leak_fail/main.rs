use std::any::Any;

// Separate, so that no stale stack slot of `main` still holds the pointer.
#[inline(never)]
fn leak(x: u16) {
    let value: Box<dyn Any> = Box::new(x);
    if let Ok(v) = value.downcast::<u16>() {
        std::mem::forget(v);
    }
}

#[inline(never)]
fn overwrite_stack(x: u16) -> usize {
    let words = [x as usize; 64];
    words[(x % 64) as usize]
}

fn main() {
    let x = esbmc::any_u16();
    leak(x);
    assert!(overwrite_stack(x) == x as usize);
}
