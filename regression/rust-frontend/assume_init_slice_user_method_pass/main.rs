use std::mem::MaybeUninit;

trait Own {
    unsafe fn assume_init_ref(&self, n: usize) -> usize;
    unsafe fn assume_init_mut(&self) -> usize;
}

impl Own for [MaybeUninit<u8>] {
    unsafe fn assume_init_ref(&self, n: usize) -> usize {
        self.len() + n
    }
    unsafe fn assume_init_mut(&self) -> usize {
        self.len()
    }
}

fn main() {
    let buf = [MaybeUninit::<u8>::uninit(); 2];
    assert!(unsafe { Own::assume_init_ref(&buf[..], 1) } == 3);
    assert!(unsafe { Own::assume_init_mut(&buf[..]) } == 2);
}
