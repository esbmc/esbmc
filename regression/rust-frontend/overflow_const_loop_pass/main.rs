// core's mod_inv exits a loop on the overflow flag of a multiplication of
// constants while the other exit depends on a nondeterministic value
// (esbmc#12380). The loop runs at most four times.
fn main() {
    let m = esbmc::any_usize();
    esbmc::assume(m > 0 && m.is_power_of_two());
    let mut mod_gate: usize = 16;
    loop {
        if mod_gate >= m {
            break;
        }
        let (new_gate, overflow) = mod_gate.overflowing_mul(mod_gate);
        if overflow {
            break;
        }
        mod_gate = new_gate;
    }
    assert!(
        mod_gate == 16 || mod_gate == 256 || mod_gate == 65536 || mod_gate == 1 << 32
    );
}
