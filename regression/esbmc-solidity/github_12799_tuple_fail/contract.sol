// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint public x;

    modifier after_() {
        _;
        x = 5;
    }

    function pair(uint a) public after_ returns (uint, uint) {
        return (a, a + 1);
    }

    function test() public {
        (uint p, uint q) = pair(3);
        assert(p == 3);
        assert(q == 4);
        assert(x == 6);
    }
}
