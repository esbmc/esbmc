#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Shape {
    Pair(u8, u16),
    Word(u32),
    Empty,
}

fn main() {
    let x = [Shape::Word(0x01020304), Shape::Pair(5, 6), Shape::Empty];
    let y = x;
    let p = &raw const y as *const u8;
    unsafe {
        assert!(*p.add(4) == 4 && *p.add(5) == 3 && *p.add(7) == 1);
        assert!(*p.add(8) == 0 && *p.add(12) == 5 && *p.add(14) == 6);
        let v = *p.add(16);
        assert!(v == 2);
    }
}
