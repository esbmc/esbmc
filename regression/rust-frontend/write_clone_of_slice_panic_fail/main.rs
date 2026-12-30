use std::mem::MaybeUninit;

struct Picky(u8);

impl Clone for Picky {
    fn clone(&self) -> Self {
        assert!(self.0 != 77);
        Picky(self.0)
    }
}

fn main() {
    let src = [Picky(1), Picky(esbmc::any_u8())];
    let mut buf = [const { MaybeUninit::<Picky>::uninit() }; 2];
    buf.write_clone_of_slice(&src);
}
