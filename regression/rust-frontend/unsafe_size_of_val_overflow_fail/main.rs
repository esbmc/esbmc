fn main() {
    let array = [esbmc::any_u32(); 4];
    let len = esbmc::any_usize();
    esbmc::assume(len > 4611686018427387904);
    // len * 4 overflows usize: the slice has no size.
    let slice = core::ptr::slice_from_raw_parts(array.as_ptr(), len);
    let _ = core::mem::size_of_val(unsafe { &*slice });
}
