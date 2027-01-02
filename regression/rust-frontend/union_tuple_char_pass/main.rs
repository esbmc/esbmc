union Bits {
    pair: (bool, char),
    numbers: [u32; 2],
}

fn main() {
    let on = esbmc::any_bool();
    let mut b = Bits { numbers: [0, 0] };
    b.pair = (on, 'x');
    let pair = unsafe { b.pair };
    assert!(pair.0 == on && pair.1 == 'x');
}
