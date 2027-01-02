union Bits {
    pair: (bool, char),
    numbers: [u32; 2],
}

fn main() {
    let b = Bits { numbers: [0xd800, 0xd800] };
    let pair = unsafe { b.pair };
    assert!(pair == pair);
}
