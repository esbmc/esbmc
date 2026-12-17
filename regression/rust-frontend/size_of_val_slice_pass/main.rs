struct Pair {
    a: u8,
    b: u32,
}

fn main() {
    let word = esbmc::any_u32();
    assert_eq!(core::mem::size_of_val(&word), 4);
    assert_eq!(core::mem::align_of_val(&word), 4);
    let pair = Pair { a: 1, b: 2 };
    assert_eq!(core::mem::size_of_val(&pair), 8);
    assert_eq!(core::mem::align_of_val(&pair), 4);
    assert_eq!(core::mem::size_of_val(&()), 0);
    assert_eq!(core::mem::size_of_val(&i128::MAX), 16);

    let array = [word; 5];
    let len = esbmc::any_usize();
    esbmc::assume(len <= 5);
    let slice = &array[..len];
    assert_eq!(core::mem::size_of_val(slice), len * 4);
    assert_eq!(core::mem::align_of_val(slice), 4);
    assert_eq!(core::mem::size_of_val(&[1u8, 2, 3, 4][..3]), 3);
    assert_eq!(core::mem::size_of_val("hello"), 5);
    assert_eq!(core::mem::align_of_val("hello"), 1);
}
