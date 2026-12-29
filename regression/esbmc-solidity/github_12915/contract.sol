// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint x;

    modifier nonZeroSender() {
        require(msg.sender != address(0));
        _;
    }
    modifier above(uint k) {
        require(k > 1);
        _;
        x += k;
    }

    function set(uint v) internal above(v) { x = v - 1; }

    function test() public nonZeroSender {
        set(3);
        assert(x == 5);
    }
}
