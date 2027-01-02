#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Shape {
    Pair(u8, u16),
    Word(u32),
}

fn main() {
    let x = [Shape::Pair(1, 2), Shape::Word(3)];
    let y = x[1];
    let p = &raw const y as *const u8;
    let v = unsafe { *p.add(0) };
    assert!(v == 1);
}
