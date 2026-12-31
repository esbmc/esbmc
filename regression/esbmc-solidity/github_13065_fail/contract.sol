// SPDX-License-Identifier: MIT
pragma solidity >=0.8.0;

contract C {
    function same(address a) public view {
        assert(a.balance == a.balance);
    }

    // The addresses differ only above the low 64 bits.
    function distinct(address a, address b) public view {
        require(uint160(a) < 2**100 && uint160(b) == uint160(a) + 2**64);
        assert(a.balance == b.balance);
    }

    function reassigned(address a, address b) public view {
        uint x = a.balance;
        a = b;
        assert(a.balance == x);
    }

    function read(address a) internal view returns (uint) {
        return a.balance;
    }

    function pay(address payable a) public payable {
        uint b = read(a);
        a.transfer(1);
        assert(read(a) == b);
    }
}
