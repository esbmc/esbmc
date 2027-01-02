// Only one variant has values, though the enum has two.
use std::convert::Infallible;
fn main() {
    let n = esbmc::any_u8();
    let mut v: Vec<Result<u8, Infallible>> = vec![Ok(n)];
    v.push(Ok(1));
    let x = match v[0] {
        Ok(x) => x,
        Err(e) => match e {},
    };
    assert!(x == n && v[1].is_ok());

    let w: Vec<Result<Infallible, u16>> = vec![Err(n as u16), Err(2)];
    let p = w.as_ptr() as *const u16;
    assert!(unsafe { p.read() } == n as u16 && unsafe { p.add(1).read() } == 2);
    assert!(w[1].is_err());
}
