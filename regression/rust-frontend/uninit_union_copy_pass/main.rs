#[repr(C)]
#[derive(Clone, Copy)]
union U {
    word: u32,
    half: u16,
}

fn make() -> U {
    U { half: 1 }
}

fn main() {
    let mut u = make();
    let v = u;
    assert!(unsafe { v.half } == 1);
    u.word = 3;
    let w = u;
    assert!(unsafe { w.word } == 3);
}
