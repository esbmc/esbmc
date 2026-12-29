// Each element is dropped once, whichever of the calls moved it.
struct Counted(#[allow(dead_code)] ());
static mut DROPS: u32 = 0;
impl Drop for Counted {
    fn drop(&mut self) {
        unsafe { DROPS += 1 }
    }
}

fn main() {
    let (mut v, mut w) = (Vec::new(), Vec::new());
    v.push(Counted(()));
    v.insert(0, Counted(()));
    w.push(Counted(()));
    v.append(&mut w);
    assert!(unsafe { DROPS } == 0);
    drop(v.remove(1));
    assert!(unsafe { DROPS } == 1);
    drop(v.swap_remove(0));
    assert!(unsafe { DROPS } == 2);
    drop(v);
    drop(w);
    assert!(unsafe { DROPS } == 3);
}
