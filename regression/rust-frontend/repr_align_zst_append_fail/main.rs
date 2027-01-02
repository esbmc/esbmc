// The appended elements count.
#[repr(align(4))]
struct Z;
fn main() {
    let (mut v, mut w) = (Vec::new(), Vec::new());
    v.push(Z);
    w.push(Z);
    v.append(&mut w);
    assert!(v.len() == 1);
}
