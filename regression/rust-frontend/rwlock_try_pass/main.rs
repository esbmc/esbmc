use std::sync::RwLock;

fn main() {
    let l = RwLock::new(esbmc::any_u8());
    {
        let _r = l.read().unwrap();
        assert!(l.try_read().is_ok());
        assert!(l.try_write().is_err());
    }
    {
        let _w = l.write().unwrap();
        assert!(l.try_read().is_err());
        assert!(l.try_write().is_err());
    }
    assert!(l.try_write().is_ok());
}
