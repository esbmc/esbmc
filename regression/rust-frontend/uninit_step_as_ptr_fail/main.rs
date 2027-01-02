#[repr(C)]
struct A {
    bytes: [u8; 3],
    n: u32,
}

fn main() {
    let a = A {
        bytes: [1, 2, 3],
        n: 4,
    };
    let p = a.bytes.as_ptr();
    let x = unsafe { *p.add(3) };
    assert!(x == x);
    let _ = a.n;
}
