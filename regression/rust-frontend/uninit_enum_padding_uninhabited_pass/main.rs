#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Shape {
    Short(u16),
    Never(u32, core::convert::Infallible),
}

fn main() {
    let x = Shape::Short(3);
    let y = x;
    let p = &raw const y as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == 3);
}
