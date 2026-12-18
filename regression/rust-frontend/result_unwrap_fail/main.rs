#[derive(Debug)]
enum Error {
    Zero,
    TooBig(u8),
}

fn check(x: u8) -> Result<u8, Error> {
    if x == 0 {
        Err(Error::Zero)
    } else if x > 200 {
        Err(Error::TooBig(x))
    } else {
        Ok(x)
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x != 0);
    let v = check(x).unwrap();
    assert!(v <= 200);
}
