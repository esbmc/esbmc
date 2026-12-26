// The box, the private error in it and its text are freed on drop.
use std::error::Error;

fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    match x {
        0 => Err("zero".into()),
        1 => Err(String::from("one").into()),
        _ => Ok(x),
    }
}

fn main() {
    let x = esbmc::any_u8();
    let result = check(x);
    assert!(result.is_err() == (x < 2));
}
