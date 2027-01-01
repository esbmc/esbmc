#[derive(Debug)]
enum Fault {
    Large(#[allow(dead_code)] u8),
}

fn check(x: u8) -> Result<u8, Fault> {
    if x > 9 {
        return Err(Fault::Large(x));
    }
    Ok(x)
}

fn main() -> Result<(), Fault> {
    let y = check(esbmc::any_u8())?;
    assert!(y <= 9);
    Ok(())
}
