// `async` is a name, `::m` is in this crate and `dyn` is optional only in 2015.
mod m {
    pub trait Get {
        fn get(&self) -> u8;
    }
    impl Get for u8 {
        fn get(&self) -> u8 {
            *self
        }
    }
    pub fn async(x: &Get) -> u8 {
        x.get()
    }
}

fn main() {
    let x = esbmc::any_u8();
    assert!(::m::async(&x) == x);
}
