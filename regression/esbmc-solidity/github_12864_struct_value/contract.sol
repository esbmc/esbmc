// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    struct S { uint x; }
    mapping(uint => S)[2] a;
    function set(mapping(uint => S)[2] storage m) internal { m[0][1].x = 2; }
    function test() public {
        set(a);
        assert(a[0][1].x != 2);
    }
}
