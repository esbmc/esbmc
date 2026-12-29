#[repr(C)]
struct Empty {}

extern "C" {
    fn f(x: &mut Empty);
}

fn main() {
    let mut x = (Empty {}, 4u8);
    unsafe { f(&mut x.0) };
    assert!(x.1 == 4);
}
