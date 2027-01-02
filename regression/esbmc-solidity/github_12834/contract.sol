// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.0;

contract C {
    mapping(uint => uint) a;
    mapping(uint => uint) b;
    function set(mapping(uint => uint) storage m) internal { m[1] = 2; }
    function test() public {
        set(a);
        assert(a[1] == 2);
        assert(b[1] == 0);
    }
}
