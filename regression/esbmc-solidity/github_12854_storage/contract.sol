// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

// D's storage does not start with B's, so B.f must run on D's own layout.
contract A {
    uint a;
    function f() public virtual returns (uint, bool) { a = 5; return (1, true); }
}
contract B is A {
    uint b;
    function f() public virtual override returns (uint, bool) {
        b = 6;
        (uint r, bool ok) = super.f();
        return (r + 1, ok);
    }
}
contract X { uint x; }
contract D is X, B {
    uint d;
    function f() public override returns (uint, bool) { return super.f(); }
    function test() public {
        x = 9;
        d = 8;
        (uint r, bool ok) = f();
        assert(r == 2 && ok);
        assert(a == 5 && b == 6);
        assert(x == 9 && d == 8);
    }
}
