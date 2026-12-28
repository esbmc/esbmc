fn main() {
    let b = Box::into_raw(Box::new(4u32));
    let mut i = 0u32;
    esbmc::loop_invariant(|| i <= 1);
    while i < 1 { unsafe { drop(Box::from_raw(b)); } i += 1; }
    let v = unsafe { *b };
    assert!(v == 4 || v != 4);
}
