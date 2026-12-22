// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint public x;

    modifier m() {
        _;
    }

    function set(uint v) public m {
        x = v;
    }

    function test() public {
        set(7);
        assert(x == 7);
        assert(x == 8);
    }
}
