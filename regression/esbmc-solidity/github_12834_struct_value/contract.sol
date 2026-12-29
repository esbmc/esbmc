// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    struct S { uint x; }
    mapping(uint => S) a;
    mapping(uint => uint) b;
    function set(mapping(uint => uint) storage m) internal { m[1] = 2; }
    function test() public {
        set(b);
        a[1].x = 4;
        assert(a[1].x != 4);
    }
}
