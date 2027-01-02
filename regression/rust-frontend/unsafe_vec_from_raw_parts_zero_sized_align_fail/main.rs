#[repr(align(4))]
struct Z;

fn main() {
    let p = 2 as *mut Z;
    let w = unsafe { Vec::from_raw_parts(p, 1, 1) };
    assert!(w.as_slice().len() == w.len());
}
