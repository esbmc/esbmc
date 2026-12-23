// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract A {
    event X(uint);
    error E(uint);
}

library L {
    struct S { uint a; uint b; }
}

contract C is A {
    function check(uint x) internal pure {
        if (x > 1) revert A.E(x);
    }

    function test(uint x) public {
        emit A.X(1);
        check(x);
        assert(x <= 1);
        L.S memory s = L.S({b: 3, a: 2});
        assert(s.a == 2 && s.b == 3);
    }
}
