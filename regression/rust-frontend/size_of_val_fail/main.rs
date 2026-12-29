fn main() {
    let array = [esbmc::any_u32(); 5];
    let len = esbmc::any_usize();
    esbmc::assume(len <= 5);
    // The slice holds `len` words of 4 bytes, not `len` bytes.
    assert_eq!(core::mem::size_of_val(&array[..len]), len);
}
