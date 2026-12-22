// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

library L {
    struct S {
        uint v;
    }

    modifier m() {
        _;
    }

    function set(S storage s, uint a) internal m {
        s.v = a;
    }
}

contract C {
    L.S s;

    function test() public {
        s.v = 0;
        L.set(s, 2);
        assert(s.v == 0);
    }
}
