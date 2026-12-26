use std::mem::MaybeUninit;

fn main() {
    let o = Some(MaybeUninit::new(3u32));
    if let Some(m) = o {
        assert!(unsafe { *m.as_ptr() } == 3);
    }
}
