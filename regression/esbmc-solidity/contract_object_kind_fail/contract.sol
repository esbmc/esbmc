// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract A {
    uint public n;
    function inc() public { n = n + 1; }
    function get() public view returns (uint) { return n; }
}

// The inductive step cannot havoc what test() writes through a, so it must not
// decide: the claim fails in the sixth call.
contract C {
    A a;
    constructor() { a = new A(); }
    function test() public {
        a.inc();
        assert(a.get() < 6);
    }
}
