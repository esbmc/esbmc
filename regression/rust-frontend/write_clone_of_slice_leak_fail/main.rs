use std::mem::MaybeUninit;

fn main() {
    let src = [Box::new(3u32), Box::new(4)];
    let mut buf = [const { MaybeUninit::<Box<u32>>::uninit() }; 2];
    buf.write_clone_of_slice(&src);
}
