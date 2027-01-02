#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

const COUNT: Word = Word { whole: 3 };

fn main() {
    let x = esbmc::any_u8() as u32;
    let mut sum = 0;
    let mut i = 0;
    while i < unsafe { COUNT.whole } {
        sum += x;
        i += 1;
    }
    assert!(sum == 3 * x);
}
