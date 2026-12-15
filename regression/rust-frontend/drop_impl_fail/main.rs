// A destructor runs when its value goes out of scope, also inside a box, an
// `Option` and a struct field, and its assertion is checked there.
struct Bomb {
    v: u8,
}

impl Drop for Bomb {
    fn drop(&mut self) {
        assert!(self.v != 7, "bomb exploded");
    }
}

struct Holder {
    _b: Option<Box<Bomb>>,
}

fn main() {
    let v = esbmc::any_u8();
    let safe = Bomb { v: 1 };
    assert!(safe.v == 1);
    let _h = Holder {
        _b: Some(Box::new(Bomb { v })),
    };
}
