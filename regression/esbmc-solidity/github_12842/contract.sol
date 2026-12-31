// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function test() public pure {
        uint a;
        uint b;
        uint c;
        (a, (b, c)) = (1, (2, 3));
        assert(a == 1 && b == 2 && c == 3);
        (a, (b, c)) = (b, (c, a));
        assert(a == 2 && b == 3 && c == 1);
    }
}
