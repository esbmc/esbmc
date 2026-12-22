// `assume_init` of a box nothing wrote: the frontend does not track
// initialisation, so a call in the crate stays rejected.
fn main() {
    let b = Box::<u32>::new_uninit();
    let b = unsafe { b.assume_init() };
    assert!(*b == 0);
}
