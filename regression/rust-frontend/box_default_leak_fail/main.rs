#[inline(never)]
fn leak() {
    let b: Box<i64> = Box::default();
    std::mem::forget(b);
}
#[inline(never)]
fn scribble() -> u64 {
    let a = [esbmc::any_u64(); 64];
    a.iter().fold(0, |s, x| s ^ x)
}
fn main() {
    leak();
    let _ = scribble();
}
