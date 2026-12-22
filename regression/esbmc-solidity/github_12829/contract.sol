// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    function pair(bool early) internal pure returns (uint x, uint y, uint) {
        x = 1;
        if (early) return (7, 8, 9);
        y = 2;
    }

    function test() public pure returns (uint x, uint y) {
        (uint a, uint b, uint c) = pair(false);
        assert(a == 1 && b == 2);
        (a, b, ) = pair(true);
        assert(a == 7 && b == 8);
        assert(c == 0);
        x = a;
        y = b;
    }
}
