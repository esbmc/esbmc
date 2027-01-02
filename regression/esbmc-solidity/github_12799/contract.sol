// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint public x;
    address owner;

    modifier onlyOwner() {
        require(msg.sender == owner);
        _;
    }
    modifier atLeast(uint min) {
        if (min > 3) {
            _;
            x += 1;
        }
    }

    constructor() { owner = msg.sender; }

    function set(uint v) public onlyOwner { x = v; }
    function id(uint a) internal onlyOwner returns (uint) { return a; }
    function pick(uint a) internal atLeast(a) returns (uint r) {
        if (a == 5) return 50;
        r = a;
    }

    function test() public onlyOwner {
        set(7);
        assert(x == 7);
        assert(id(9) == 9);
        assert(pick(5) == 50);
        assert(x == 8);
        assert(pick(2) == 0);
        assert(x == 8);
    }
}
