use std::convert::Infallible;
fn same(a: &Infallible, b: &Infallible) -> bool { std::mem::discriminant(a) == std::mem::discriminant(b) }
fn main() { let r: Result<u32, Infallible> = Ok(3); match &r { Ok(x) => assert!(*x == 3), Err(e) => assert!(same(e, e)) } }
