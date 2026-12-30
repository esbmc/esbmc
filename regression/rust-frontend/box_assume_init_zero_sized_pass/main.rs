#[repr(align(8))]
struct Marker([u32; 0]);

fn main() {
    let b = Box::<()>::new_uninit();
    assert!(unsafe { *b.assume_init() } == ());
    let b = Box::<Marker>::new_uninit();
    assert!(unsafe { b.assume_init() }.0.len() == 0);
    let s = Box::<[Marker]>::new_uninit_slice(3);
    assert!(unsafe { s.assume_init() }.len() == 3);
}
