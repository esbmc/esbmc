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
    {
        let r = a.each_ref();
        assert!(r[0].id == 1 && *r[0].value == x);
        assert!(r[1].id == 2 && *r[1].value == 9);
    }
    for p in a.each_mut() {
        *p.value = p.id as u8;
    }
    // The references dropped nothing.
    assert!(*a[0].value == 1);
    assert!(*a[1].value == 2);
}
