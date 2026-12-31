#[repr(C, u8)]
#[derive(Clone, Copy)]
enum Shape {
    Pair(u8, u16),
    Word(u32),
    Empty,
}

fn main() {
    let word = esbmc::any_bool();
    let x = if word { Shape::Word(7) } else { Shape::Pair(5, 6) };
    let p = &raw const x as *const u8;
    if word {
        assert!(unsafe { *p.add(5) } == 0);
    }
}
