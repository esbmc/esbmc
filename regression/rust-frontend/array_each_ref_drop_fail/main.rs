struct Pair {
    id: u32,
    value: Box<u8>,
}

fn main() {
    let x = esbmc::any_u8();
    let mut a = [
        Pair { id: 1, value: Box::new(x) },
        Pair { id: 2, value: Box::new(9) },
    ];
    for p in a.each_mut() {
        *p.value = p.id as u8;
    }
    assert!(*a[0].value == 1);
    // The second box now holds its own id.
    assert!(*a[1].value == 1);
}
