use std::cell::Cell;
use std::mem::MaybeUninit;

struct Counted<'a> {
    value: u8,
    clones: &'a Cell<u8>,
}

impl Clone for Counted<'_> {
    fn clone(&self) -> Self {
        self.clones.set(self.clones.get() + 1);
        Counted {
            value: self.value ^ 1,
            clones: self.clones,
        }
    }
}

fn main() {
    let x = esbmc::any_u8();
    let clones = Cell::new(0);
    let src = [
        Counted {
            value: x,
            clones: &clones,
        },
        Counted {
            value: 6,
            clones: &clones,
        },
    ];
    let mut buf = [const { MaybeUninit::<Counted>::uninit() }; 2];
    let s = buf.write_clone_of_slice(&src);
    assert!(s[0].value == x ^ 1 && s[1].value == 7);
    assert!(clones.get() == 2);
}
