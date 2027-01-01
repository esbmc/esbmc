use std::mem;
fn partition_dedup_by<T, F>(this: &mut [T], mut same_bucket: F) -> (&mut [T], &mut [T])
where
    F: FnMut(&mut T, &mut T) -> bool,
{
    let len = this.len();
    if len <= 1 {
        return (this, &mut []);
    }
    let ptr = this.as_mut_ptr();
    let mut next_read: usize = 1;
    let mut next_write: usize = 1;
    unsafe {
        esbmc::loop_invariant(|| 1 <= next_write && next_write <= next_read && next_read <= len);
        while next_read < len {
            let ptr_read = ptr.add(next_read);
            let prev_ptr_write = ptr.add(next_write - 1);
            if !same_bucket(&mut *ptr_read, &mut *prev_ptr_write) {
                if next_read != next_write {
                    let ptr_write = prev_ptr_write.add(1);
                    mem::swap(&mut *ptr_read, &mut *ptr_write);
                }
                next_write += 1;
            }
            next_read += 1;
        }
    }
    this.split_at_mut(next_write)
}
fn main() {
    let mut a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let (x, y) = partition_dedup_by(&mut a, |p, q| p == q);
    assert!(x.len() + y.len() == 4 && x.len() >= 1);
}
