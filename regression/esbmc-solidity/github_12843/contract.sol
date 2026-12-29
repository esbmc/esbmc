// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public pure {
        uint b;
        uint a;
        bool f;
        (((b))) = 23;
        assert(b == 23);
        ((a, f)) = (2, true);
        assert(a == 2 && f);
    }
}
