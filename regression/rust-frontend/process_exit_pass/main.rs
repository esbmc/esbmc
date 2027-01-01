fn digit(x: u8) -> Result<u8, u8> {
    if x < 10 {
        Ok(x)
    } else {
        Err(x)
    }
}

fn main() {
    let x = digit(esbmc::any_u8()).unwrap_or_else(|e| std::process::exit(e.into()));
    assert!(x < 10);
}
