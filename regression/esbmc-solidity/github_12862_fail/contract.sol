// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract A {
    uint public x = 0;
    uint y = f();

    function f() public returns (uint) { ++x; return 42; }
}

contract B is A {
    function test() public view { assert(y == 41); }
}
