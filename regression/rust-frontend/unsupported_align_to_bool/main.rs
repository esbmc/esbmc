fn main() {
    let a = [1u8, 2, 3, 4];
    let (_, m, _) = unsafe { a.align_to::<bool>() };
    assert!(m.len() <= 4);
}
