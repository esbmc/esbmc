#[repr(C)]
struct Buffer {
    data: *mut u8,
}

extern "C" {
    fn fill(b: &Buffer);
}

fn main() {
    let mut x = 1;
    let b = Buffer { data: &mut x };
    unsafe { fill(&b) };
    assert!(x == 1);
}
