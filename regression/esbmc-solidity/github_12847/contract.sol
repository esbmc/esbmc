// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

abstract contract A {
    uint public x;

    modifier mod() virtual;
    modifier twice() virtual { _; }

    function run() internal mod twice { x = 1; }
}

contract C is A {
    modifier mod() override { _; x += 1; }
    modifier twice() override { _; x *= 2; }

    function test() public {
        run();
        assert(x == 3);
    }
}
