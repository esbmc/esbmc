#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

static TABLE: [Word; 2] = [Word { whole: 1 }, Word { whole: 512 }];

fn main() {
    let i = esbmc::any_u8() as usize % 2;
    assert!(unsafe { TABLE[i].bytes[0] } == 1);
}
