// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract C {
    uint public x;
    uint public y;

    modifier m() {
        _;
    }

    modifier bounded(uint k) {
        require(k > 1);
        y = k;
        _;
    }

    function set(uint v) public m {
        x = v;
    }

    function set(uint v, uint w) public m {
        x = v + w;
    }

    function id(uint a) public m returns (uint) {
        return a;
    }

    function nested(uint v, uint w) public m bounded(v + 1) returns (uint r) {
        r = v + w;
    }

    function test() public {
        set(7);
        assert(x == 7);
        set(1, 2);
        assert(x == 3);
        assert(id(3) == 3);
        assert(nested(4, 5) == 9);
        assert(y == 5);
    }
}
