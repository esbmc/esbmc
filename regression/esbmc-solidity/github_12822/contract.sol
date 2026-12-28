// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint sum;

    modifier add(uint n) {
        uint b = n;
        _;
        sum = sum * 10 + b;
    }

    function run() internal add(1) add(2) {}

    function test() public {
        sum = 0;
        run();
        assert(sum == 21);
    }
}
