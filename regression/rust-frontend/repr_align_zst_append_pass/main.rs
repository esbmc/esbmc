// A vector of a zero-sized type holds a dangling pointer aligned for the type
// (esbmc#12964).
#[repr(align(4))]
struct Z;
fn main() {
    let (mut v, mut w) = (Vec::new(), Vec::new());
    v.push(Z);
    w.push(Z);
    v.append(&mut w);
    assert!(v.len() == 2 && w.len() == 0);
}
