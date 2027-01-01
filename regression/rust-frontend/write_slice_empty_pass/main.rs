use std::mem::MaybeUninit;

fn main() {
    let mut buf = [const { MaybeUninit::<u32>::uninit() }; 2];
    assert!(buf[..0].write_copy_of_slice(&[]).is_empty());
    assert!(buf[2..].write_clone_of_slice(&[]).is_empty());
    let mut units = [const { MaybeUninit::<()>::uninit() }; 2];
    assert!(units.write_copy_of_slice(&[(), ()]).len() == 2);
    assert!(units.write_clone_of_slice(&[(), ()]).len() == 2);
}
