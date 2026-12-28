// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    struct One { uint256 contents; }
    struct Two { uint x; uint8[] skipped; uint y; }
    One public a;
    Two public b;

    constructor() { b.x = 5; b.y = 6; }
}

contract D {
    function test() public {
        C c = new C();
        uint256 r = c.a();
        assert(r == 0);
        (uint p, uint q) = c.b();
        assert(q == 6);
        assert(p == 5);
    }
}
