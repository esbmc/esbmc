// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract C {
    address owner;

    function twice(address a) public view {
        uint b1 = a.balance;
        uint b2 = a.balance;
        assert(b1 == b2);
    }

    function interleaved(address a, address b) public view {
        uint x = a.balance;
        uint y = b.balance;
        assert(a.balance == x && b.balance == y);
    }

    function loop(address a) public view {
        uint b = a.balance;
        for (uint i = 0; i < 2; i++) assert(a.balance == b);
    }

    function state() public view {
        assert(owner.balance == owner.balance);
        assert(address(1).balance == address(1).balance);
    }

    function self() public view {
        assert(address(this).balance == 0 || address(this).balance > 0);
        assert(address(this).codehash == address(this).codehash);
    }
}
