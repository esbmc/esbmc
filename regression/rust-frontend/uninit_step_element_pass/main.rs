#[repr(C)]
struct A {
    bytes: [u8; 3],
    n: u32,
}

fn main() {
    let mut a = A {
        bytes: [1, 2, 3],
        n: 4,
    };
    let p = std::ptr::NonNull::from(&mut a.bytes[1]);
    let x = unsafe { *p.add(1).as_ptr() };
    assert!(x == 3);
    let _ = a.n;
}
