use std::convert::Infallible;
fn main() {
    let v: Vec<Result<Infallible, u16>> = vec![Err(1), Err(esbmc::any_u16())];
    let x = unsafe { (v.as_ptr() as *const u16).add(1).read() };
    assert!(x != 9);
}
