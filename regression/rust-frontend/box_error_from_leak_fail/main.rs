// The box, the private error in it and its text are leaked by `forget`.
use std::error::Error;

fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    match x {
        0 => Err("zero".into()),
        1 => Err(String::from("one").into()),
        _ => Ok(x),
    }
}

// Separate, so that no stale stack slot of `main` still holds the pointer.
#[inline(never)]
fn leak(x: u8) {
    std::mem::forget(check(x));
}

#[inline(never)]
fn overwrite_stack(x: u8) -> u8 {
    let bytes = [x; 1024];
    bytes[x as usize]
}

fn main() {
    let x = esbmc::any_u8();
    leak(x);
    assert!(overwrite_stack(x) == x);
}
