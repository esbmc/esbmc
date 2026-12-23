// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    struct S { uint v; }
    function set(S storage a, S storage b) internal { b.v = 6; a.v = 5; }
}

contract C {
    L.S s;

    function test() public {
        s.v = 0;
        L.set(s, s);
        assert(s.v == 6);
    }
}
