use std::mem::MaybeUninit;

fn main() {
    let mut m = [MaybeUninit::<Option<u16>>::uninit(); 2];
    m[1].write(Some(5));
    let v = unsafe { *(m.as_ptr() as *const u8).add(6) };
    assert!(v == 5);
}
