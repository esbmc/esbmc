use std::mem::MaybeUninit;

fn main() {
    let o = Some(MaybeUninit::<u32>::uninit());
    if let Some(m) = o {
        let x = unsafe { *m.as_ptr() };
        assert!(x == x);
    }
}
