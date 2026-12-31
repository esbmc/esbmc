struct Limited(u8);

impl Clone for Limited {
    fn clone(&self) -> Self {
        assert!(self.0 < 200, "cloned too often");
        Limited(self.0 + 1)
    }
}

fn main() {
    let t = (true, Limited(esbmc::any_u8()));
    let _c = t.clone();
}
