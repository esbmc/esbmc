trait T<P> {
    fn get(&self) -> u8;
}
impl T<u8> for u8 {
    fn get(&self) -> u8 {
        1
    }
}
impl T<u16> for u8 {
    fn get(&self) -> u8 {
        1
    }
}

fn main() {
    let x = 7u8;
    let _narrow: &dyn T<u8> = &x;
    let wide: &dyn T<u16> = &x;
    let r: &dyn T<u8> = unsafe { *(&raw const wide as *const &dyn T<u8>) };
    assert!(r.get() == 1);
}
