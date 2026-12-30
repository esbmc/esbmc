use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut buf = [const { MaybeUninit::<u8>::uninit() }; 4];
    buf[3].write(9);
    let s = buf[..3].write_copy_of_slice(&[x, 2, 3]);
    assert!(s.len() == 3 && s[0] == x && s[1] == 2 && s[2] == 3);
    s[1] = 5;
    let all = unsafe { buf.assume_init_ref() };
    assert!(*all == [x, 5, 3, 9]);
}
