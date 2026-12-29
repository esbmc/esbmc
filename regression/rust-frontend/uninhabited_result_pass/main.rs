use std::convert::Infallible;

fn main() {
    let x = esbmc::any_u8();
    let r: Result<u8, Infallible> = Ok(x);
    let q = unsafe { (&raw const r).read() };
    match &q {
        Ok(v) => assert!(*v == x),
        Err(_) => assert!(false),
    }
    let b: Result<u8, Box<Infallible>> = Ok(x);
    let c = unsafe { (&raw const b).read() };
    assert!(c.is_ok_and(|v| v == x));
}
