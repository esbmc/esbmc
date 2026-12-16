enum Empty {}

fn next(x: u8) -> Result<u8, Empty> {
    Ok(x.wrapping_add(1))
}

fn main() {
    let x = esbmc::any_u8();
    match next(x) {
        Ok(v) => assert!(v != 0),
        Err(e) => match e {},
    }
}
