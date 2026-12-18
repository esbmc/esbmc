// Dropping an auto trait is an upcast to the same principal trait.
trait Byte {
    fn is(&self, byte: u8) -> bool;
}

impl Byte for u8 {
    fn is(&self, byte: u8) -> bool {
        *self == byte
    }
}

fn is_zero(num: Box<dyn Byte>) -> bool {
    num.is(0)
}

fn main() {
    let num = esbmc::any_u8();
    esbmc::assume(num != 0);
    let sync: Box<dyn Byte + Sync> = Box::new(num);
    assert!(!is_zero(sync));
    let send: Box<dyn Byte + Send + Sync> = Box::new(0u8);
    assert!(is_zero(send));
}
